"""Headless scrcpy frame grabber.

Runs scrcpy as a subprocess that records the phone screen as a Matroska stream
to stdout. A background thread decodes the stream with PyAV and keeps only the
newest frame in a single-slot buffer, so downstream vision code always sees the
most recent screen state and never a backlog of stale frames.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

import av
import numpy as np

logger = logging.getLogger(__name__)

PROCESS_TERMINATE_TIMEOUT_S = 3.0
READER_JOIN_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class StreamConfig:
    """Settings for the scrcpy stream."""

    serial: str
    scrcpy_bin: str = "scrcpy"
    max_size: int = 1080
    max_fps: int = 15
    video_bit_rate: str = "4M"

    def __post_init__(self) -> None:
        if not self.serial:
            raise ValueError("serial must not be empty")
        if self.max_size <= 0:
            raise ValueError("max_size must be positive")
        if self.max_fps <= 0:
            raise ValueError("max_fps must be positive")
        if not self.video_bit_rate:
            raise ValueError("video_bit_rate must not be empty")

    @classmethod
    def from_env(cls) -> "StreamConfig":
        phone_ip = os.getenv("PHONE_IP", "").strip()
        if not phone_ip:
            raise ValueError("PHONE_IP is not set; add it to your .env file")
        adb_port = os.getenv("ADB_PORT", "5555").strip()
        return cls(
            serial=f"{phone_ip}:{adb_port}",
            scrcpy_bin=os.getenv("SCRCPY_BIN", "scrcpy").strip() or "scrcpy",
            max_size=int(os.getenv("SCRCPY_MAX_SIZE", "1080").strip()),
            max_fps=int(os.getenv("SCRCPY_MAX_FPS", "15").strip()),
            video_bit_rate=os.getenv("SCRCPY_VIDEO_BIT_RATE", "4M").strip() or "4M",
        )


@dataclass(frozen=True)
class Frame:
    """A decoded screen frame. The image array is read-only."""

    image: np.ndarray  # BGR, uint8, shape (H, W, 3)
    captured_at: float  # time.monotonic() when the frame was decoded
    sequence: int  # monotonically increasing frame counter


class StreamReader:
    """Owns the scrcpy process and the decoder thread, and exposes the newest frame."""

    def __init__(self, cfg: StreamConfig) -> None:
        self._cfg = cfg
        self._frame_lock = threading.Lock()
        self._frame: Optional[Frame] = None
        self._sequence = 0
        self._control_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._stop_evt: Optional[threading.Event] = None

    @property
    def is_running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def latest(self) -> Optional[Frame]:
        with self._frame_lock:
            return self._frame

    def last_frame_at(self) -> Optional[float]:
        frame = self.latest()
        return frame.captured_at if frame is not None else None

    def start(self) -> None:
        """Start scrcpy and the decoder thread. Replaces any running session."""
        with self._control_lock:
            self._stop_locked()
            self._start_locked()

    def stop(self) -> None:
        """Stop scrcpy and the decoder thread."""
        with self._control_lock:
            self._stop_locked()

    async def restart(self) -> None:
        """Async entry point used by the ADB watchdog."""
        await asyncio.to_thread(self.start)

    def _build_command(self) -> list[str]:
        cfg = self._cfg
        return [
            cfg.scrcpy_bin,
            "--serial",
            cfg.serial,
            "--no-display",
            "--no-audio",
            "--no-control",
            f"--max-size={cfg.max_size}",
            f"--max-fps={cfg.max_fps}",
            f"--video-bit-rate={cfg.video_bit_rate}",
            "--video-codec=h264",
            "--record=-",
            "--record-format=mkv",
        ]

    def _start_locked(self) -> None:
        args = self._build_command()
        logger.info("Starting scrcpy stream for %s", self._cfg.serial)
        try:
            proc = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"scrcpy binary not found at '{self._cfg.scrcpy_bin}'; "
                "install scrcpy or set SCRCPY_BIN"
            ) from exc

        stop_evt = threading.Event()
        self._proc = proc
        self._stop_evt = stop_evt

        threading.Thread(
            target=self._drain_stderr,
            args=(proc,),
            name="scrcpy-stderr",
            daemon=True,
        ).start()

        reader = threading.Thread(
            target=self._read_loop,
            args=(proc, stop_evt),
            name="scrcpy-reader",
            daemon=True,
        )
        self._reader = reader
        reader.start()

    def _stop_locked(self) -> None:
        proc = self._proc
        reader = self._reader
        stop_evt = self._stop_evt
        self._proc = None
        self._reader = None
        self._stop_evt = None

        if stop_evt is not None:
            stop_evt.set()

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=PROCESS_TERMINATE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                logger.warning("scrcpy did not exit after terminate; killing it")
                proc.kill()
                proc.wait()

        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=READER_JOIN_TIMEOUT_S)

        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def _read_loop(self, proc: subprocess.Popen, stop_evt: threading.Event) -> None:
        serial = self._cfg.serial
        try:
            with av.open(proc.stdout, mode="r", format="matroska") as container:
                video = container.streams.video[0]
                video.thread_type = "AUTO"
                for packet in container.demux(video):
                    if stop_evt.is_set():
                        return
                    for decoded in packet.decode():
                        if stop_evt.is_set():
                            return
                        self._publish(decoded.to_ndarray(format="bgr24"))
        except Exception:
            if not stop_evt.is_set():
                logger.exception("Frame decoding failed for %s", serial)
        finally:
            logger.info("Frame reader ended for %s", serial)

    def _publish(self, image: np.ndarray) -> None:
        image.flags.writeable = False
        captured_at = time.monotonic()
        with self._frame_lock:
            self._sequence += 1
            self._frame = Frame(
                image=image,
                captured_at=captured_at,
                sequence=self._sequence,
            )

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        if proc.stderr is None:
            return
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode(errors="replace").rstrip()
            if not line:
                continue
            if "error" in line.lower():
                logger.warning("scrcpy: %s", line)
            else:
                logger.debug("scrcpy: %s", line)


__all__ = [
    "StreamConfig",
    "Frame",
    "StreamReader",
]
