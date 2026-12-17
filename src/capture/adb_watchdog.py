"""Wireless ADB watchdog.

Keeps the Wireless ADB link to the phone alive and restarts the scrcpy stream
when the link drops or frames stop arriving.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

ADB_STATE_DEVICE = "device"
ADB_STATE_UNAVAILABLE = "unavailable"
EXIT_NOT_FOUND = 127
EXIT_TIMEOUT = 124

LastFrameAt = Callable[[], Optional[float]]
RestartStream = Callable[[], Awaitable[None]]


@dataclass(frozen=True)
class WatchdogConfig:
    """Runtime settings for the ADB watchdog."""

    phone_ip: str
    adb_port: int
    adb_bin: str = "adb"
    ping_interval_s: float = 2.0
    stall_threshold_s: float = 2.0
    restart_grace_s: float = 5.0
    command_timeout_s: float = 5.0
    backoff_initial_s: float = 1.0
    backoff_max_s: float = 10.0

    def __post_init__(self) -> None:
        if not self.phone_ip:
            raise ValueError("phone_ip must not be empty")
        if not 1 <= self.adb_port <= 65535:
            raise ValueError(f"adb_port out of range: {self.adb_port}")
        if self.ping_interval_s <= 0 or self.stall_threshold_s <= 0:
            raise ValueError("ping_interval_s and stall_threshold_s must be positive")

    @property
    def serial(self) -> str:
        return f"{self.phone_ip}:{self.adb_port}"

    @classmethod
    def from_env(cls) -> "WatchdogConfig":
        phone_ip = os.getenv("PHONE_IP", "").strip()
        if not phone_ip:
            raise ValueError("PHONE_IP is not set; add it to your .env file")
        return cls(
            phone_ip=phone_ip,
            adb_port=int(os.getenv("ADB_PORT", "5555").strip()),
            adb_bin=os.getenv("ADB_BIN", "adb").strip() or "adb",
        )


async def _run_adb(cfg: WatchdogConfig, *args: str) -> tuple[int, str]:
    """Run an adb command with a timeout. Returns (exit_code, combined_output)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            cfg.adb_bin,
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except FileNotFoundError:
        logger.error(
            "adb binary not found at '%s'; install Android platform-tools or set ADB_BIN",
            cfg.adb_bin,
        )
        return EXIT_NOT_FOUND, "adb not found"

    try:
        stdout, _ = await asyncio.wait_for(
            proc.communicate(), timeout=cfg.command_timeout_s
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        logger.warning(
            "adb %s timed out after %.1fs", " ".join(args), cfg.command_timeout_s
        )
        return EXIT_TIMEOUT, "timeout"

    code = proc.returncode if proc.returncode is not None else -1
    return code, stdout.decode(errors="replace").strip()


async def get_state(cfg: WatchdogConfig) -> str:
    """Return the adb state for the phone: 'device', 'offline', or 'unavailable'."""
    rc, out = await _run_adb(cfg, "-s", cfg.serial, "get-state")
    if rc != 0 or not out:
        return ADB_STATE_UNAVAILABLE
    return out.splitlines()[-1].strip()


async def connect(cfg: WatchdogConfig) -> bool:
    """Run `adb connect` and return True only if the phone reports a connection."""
    rc, out = await _run_adb(cfg, "connect", cfg.serial)
    ok = rc == 0 and "connected to" in out.lower()
    if not ok:
        logger.warning(
            "adb connect to %s failed: %s", cfg.serial, out or f"exit code {rc}"
        )
    return ok


class AdbWatchdog:
    """Monitors the ADB link and frame stream, and repairs them when they fail.

    - If the phone is not in the 'device' state, reconnects with exponential
      backoff and restarts the stream once the link is back.
    - If the link is up but no frame has arrived within the stall threshold,
      restarts the stream. A grace period after each restart prevents restart loops.
    """

    def __init__(
        self,
        cfg: WatchdogConfig,
        last_frame_at: LastFrameAt,
        restart_stream: RestartStream,
    ) -> None:
        self._cfg = cfg
        self._last_frame_at = last_frame_at
        self._restart_stream = restart_stream
        self._started_at = time.monotonic()
        self._grace_until = 0.0
        self._backoff = cfg.backoff_initial_s
        self._link_up: Optional[bool] = None

    async def run(self, stop: asyncio.Event) -> None:
        logger.info("ADB watchdog started for %s", self._cfg.serial)
        try:
            while not stop.is_set():
                try:
                    await self._tick(stop)
                except Exception:
                    logger.exception("ADB watchdog tick failed; retrying next interval")
                await self._sleep(stop, self._cfg.ping_interval_s)
        finally:
            logger.info("ADB watchdog stopped for %s", self._cfg.serial)

    async def _tick(self, stop: asyncio.Event) -> None:
        state = await get_state(self._cfg)

        if state == ADB_STATE_DEVICE:
            if self._link_up is False:
                logger.info("ADB link to %s restored", self._cfg.serial)
            self._link_up = True
            self._backoff = self._cfg.backoff_initial_s
            if self._is_stalled():
                logger.warning(
                    "No frames from %s within %.1fs; restarting stream",
                    self._cfg.serial,
                    self._cfg.stall_threshold_s,
                )
                await self._restart()
            return

        if self._link_up is not False:
            logger.warning(
                "ADB link to %s is '%s'; reconnecting", self._cfg.serial, state
            )
        self._link_up = False

        if await connect(self._cfg):
            await self._restart()
            return

        await self._sleep(stop, self._backoff)
        self._backoff = min(self._backoff * 2, self._cfg.backoff_max_s)

    def _is_stalled(self) -> bool:
        now = time.monotonic()
        if now < self._grace_until:
            return False
        last = self._last_frame_at()
        reference = last if last is not None else self._started_at
        return (now - reference) > self._cfg.stall_threshold_s

    async def _restart(self) -> None:
        self._grace_until = time.monotonic() + self._cfg.restart_grace_s
        try:
            await self._restart_stream()
        except Exception:
            logger.exception("Failed to restart scrcpy stream for %s", self._cfg.serial)

    @staticmethod
    async def _sleep(stop: asyncio.Event, seconds: float) -> None:
        try:
            await asyncio.wait_for(stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass


__all__ = [
    "WatchdogConfig",
    "AdbWatchdog",
    "get_state",
    "connect",
]
