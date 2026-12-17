"""Rare Claude Vision fallback.

Runs only when the reconciler reports a LOW_CONFIDENCE event, which means local template
matching has stayed below the confidence threshold for longer than the hold time.

Each call:
- crops the frame to the union of the configured regions from config/rois.json
- encodes the crop as a 75%-quality JPEG
- saves the JPEG to logs/vision_fallbacks/ for future template extraction
- asks claude-sonnet-4-6 for an ObservedState through a forced tool call
- returns an ObservedState, or None on timeout, API error, or unreadable output

Calls are rate-limited, at most one is in flight at a time, and the saved image folder
is pruned to MAX_SAVED_FALLBACKS.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from anthropic import APIError, AsyncAnthropic

from src.engine.reconciler import EventType, GameEvent
from src.vision.detector import Layout, ObservedState, load_layout

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs" / "vision_fallbacks"

MODEL = "claude-sonnet-4-6"
JPEG_QUALITY = 75
API_TIMEOUT_S = 8.0
MIN_INTERVAL_S = 5.0
MAX_TOKENS = 400
MAX_SAVED_FALLBACKS = 500
MAX_HAND_CARDS = 13
MAX_TABLE_CARDS = 8
MAX_SEAT_INDEX = 3
UNVERIFIED_CONFIDENCE_CAP = 0.5

CARD_RE = re.compile(r"^(10|[2-9JQKA])[SHDC]$")

OBSERVE_TOOL_NAME = "record_observed_state"
OBSERVE_TOOL: dict[str, Any] = {
    "name": OBSERVE_TOOL_NAME,
    "description": (
        "Record the game state visible in the screenshot. Call this tool exactly once."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "confidence": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": "How sure you are that every card was read correctly.",
            },
            "is_my_turn": {"type": "boolean"},
            "active_seat": {
                "type": ["integer", "null"],
                "minimum": 0,
                "maximum": MAX_SEAT_INDEX,
                "description": "Seat index whose turn it is, or null if unclear.",
            },
            "my_hand": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": MAX_HAND_CARDS,
                "description": "The local player's cards, such as AS, 10H, 7D.",
            },
            "table_cards": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": MAX_TABLE_CARDS,
                "description": "Cards played in the current trick.",
            },
            "discard_top": {
                "type": ["string", "null"],
                "description": "Top card of the discard pile, or null if none.",
            },
        },
        "required": [
            "confidence",
            "is_my_turn",
            "active_seat",
            "my_hand",
            "table_cards",
            "discard_top",
        ],
        "additionalProperties": False,
    },
}

INSTRUCTION = (
    "This is a cropped screenshot of a card game on a phone. Read the local player's hand, "
    "the table cards, the top discard card, and whose turn it is. Write each card as its rank "
    "followed by its suit letter: S, H, D, or C, for example AS, 10H, 7D. If the screen is not "
    "the card table (a popup, menu, or loading screen), return empty lists, is_my_turn false, "
    "and confidence 0.0. Call the record_observed_state tool once."
)


@dataclass(frozen=True)
class VisionReading:
    state: ObservedState
    image_path: Optional[Path]
    sidecar_path: Optional[Path]


def _union_bounds(layout: Layout) -> tuple[float, float, float, float]:
    boxes = [region.bounds for region in layout.regions.values()]
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def crop_board(frame_bgr: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    x1 = max(0, int(round(bounds[0] * width)))
    y1 = max(0, int(round(bounds[1] * height)))
    x2 = min(width, int(round(bounds[2] * width)))
    y2 = min(height, int(round(bounds[3] * height)))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return frame_bgr
    return crop


def encode_jpeg(image_bgr: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()


def _clean_cards(raw: Any, limit: int, label: str) -> tuple[list[str], bool]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be an array")
    if len(raw) > limit:
        raise ValueError(f"{label} has more than {limit} entries")

    cards: list[str] = []
    dropped = False
    for item in raw:
        if not isinstance(item, str):
            dropped = True
            continue
        code = item.strip().upper()
        if not CARD_RE.match(code) or code in cards:
            dropped = True
            continue
        cards.append(code)
    return cards, dropped


def _validate_observation(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Observation is not an object")

    confidence = data.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a number")
    confidence = min(1.0, max(0.0, float(confidence)))

    is_my_turn = data.get("is_my_turn")
    if not isinstance(is_my_turn, bool):
        raise ValueError("is_my_turn must be a boolean")

    active_seat = data.get("active_seat")
    if active_seat is not None:
        if isinstance(active_seat, bool) or not isinstance(active_seat, int):
            raise ValueError("active_seat must be an integer or null")
        if not 0 <= active_seat <= MAX_SEAT_INDEX:
            raise ValueError("active_seat is outside 0..3")

    hand, hand_dropped = _clean_cards(data.get("my_hand", []), MAX_HAND_CARDS, "my_hand")
    table, table_dropped = _clean_cards(data.get("table_cards", []), MAX_TABLE_CARDS, "table_cards")

    discard_top = data.get("discard_top")
    discard_dropped = False
    if discard_top is not None:
        if not isinstance(discard_top, str):
            raise ValueError("discard_top must be a string or null")
        code = discard_top.strip().upper()
        if CARD_RE.match(code):
            discard_top = code
        else:
            discard_top = None
            discard_dropped = True

    if hand_dropped or table_dropped or discard_dropped:
        confidence = min(confidence, UNVERIFIED_CONFIDENCE_CAP)

    return {
        "confidence": confidence,
        "is_my_turn": is_my_turn,
        "active_seat": active_seat,
        "my_hand": hand,
        "table_cards": table,
        "discard_top": discard_top,
    }


class ClaudeVision:
    """Asynchronous, rate-limited Claude Vision reader for unreadable frames."""

    def __init__(
        self,
        layout: Optional[Layout] = None,
        api_key: Optional[str] = None,
        client: Optional[AsyncAnthropic] = None,
        timeout_s: float = API_TIMEOUT_S,
        min_interval_s: float = MIN_INTERVAL_S,
        log_dir: Path = LOG_DIR,
        model: str = MODEL,
    ) -> None:
        self._layout = layout or load_layout()
        self._bounds = _union_bounds(self._layout)
        self._timeout_s = timeout_s
        self._min_interval_s = min_interval_s
        self._log_dir = log_dir
        self._model = model
        self._client: Optional[AsyncAnthropic] = client
        self._lock = asyncio.Lock()
        self._last_call = float("-inf")
        self._sequence = 0

        if self._client is None:
            key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY", "").strip()
            if key:
                self._client = AsyncAnthropic(api_key=key, max_retries=1, timeout=timeout_s)
            else:
                logger.warning("ANTHROPIC_API_KEY is not set; Claude Vision fallback is disabled")

    @property
    def enabled(self) -> bool:
        return self._client is not None

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    async def handle_event(
        self,
        event: GameEvent,
        frame_bgr: np.ndarray,
    ) -> Optional[VisionReading]:
        if event.type != EventType.LOW_CONFIDENCE:
            return None
        return await self.read_frame(frame_bgr, timestamp_ms=event.timestamp_ms)

    async def read_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> Optional[VisionReading]:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame must be a BGR image")

        if self._lock.locked():
            logger.debug("Claude Vision call already in flight; skipping")
            return None

        async with self._lock:
            now = time.monotonic()
            if now - self._last_call < self._min_interval_s:
                logger.debug("Claude Vision rate limit active; skipping")
                return None
            self._last_call = now

            ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
            crop = crop_board(frame_bgr, self._bounds)
            try:
                jpeg = encode_jpeg(crop)
            except RuntimeError as exc:
                logger.error("Could not encode fallback frame: %s", exc)
                return None

            image_path = self._save_image(jpeg, ts)

            if self._client is None:
                return None

            try:
                raw = await asyncio.wait_for(self._request(jpeg), timeout=self._timeout_s)
            except asyncio.TimeoutError:
                logger.warning("Claude Vision timed out after %.1fs", self._timeout_s)
                return None
            except APIError as exc:
                logger.warning("Claude Vision API error: %s", type(exc).__name__)
                return None
            except (ValueError, KeyError, TypeError) as exc:
                logger.warning("Claude Vision output could not be read: %s", exc)
                return None

            state = ObservedState(
                timestamp_ms=ts,
                confidence=raw["confidence"],
                is_my_turn=raw["is_my_turn"],
                my_hand=raw["my_hand"],
                table_cards=raw["table_cards"],
                discard_top=raw["discard_top"],
                active_seat=raw["active_seat"],
            )
            sidecar_path = self._save_sidecar(image_path, ts, raw)
            return VisionReading(state=state, image_path=image_path, sidecar_path=sidecar_path)

    async def _request(self, jpeg: bytes) -> dict[str, Any]:
        assert self._client is not None
        encoded = base64.standard_b64encode(jpeg).decode("ascii")
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=MAX_TOKENS,
            tools=[OBSERVE_TOOL],
            tool_choice={"type": "tool", "name": OBSERVE_TOOL_NAME},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": encoded,
                            },
                        },
                        {"type": "text", "text": INSTRUCTION},
                    ],
                }
            ],
        )

        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == OBSERVE_TOOL_NAME:
                return _validate_observation(block.input)

        raise ValueError("Claude response did not include the observation tool result")

    def _save_image(self, jpeg: bytes, ts: int) -> Optional[Path]:
        self._sequence += 1
        path = self._log_dir / f"{ts}_{self._sequence:04d}.jpg"
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpeg)
        except OSError as exc:
            logger.error("Could not save fallback image: %s", exc)
            return None
        self._prune()
        return path

    def _save_sidecar(
        self,
        image_path: Optional[Path],
        ts: int,
        observation: dict[str, Any],
    ) -> Optional[Path]:
        if image_path is None:
            return None
        sidecar = image_path.with_suffix(".json")
        payload = {
            "timestamp_ms": ts,
            "model": self._model,
            "observation": observation,
        }
        try:
            sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            logger.error("Could not save fallback sidecar: %s", exc)
            return None
        return sidecar

    def _prune(self) -> None:
        images = sorted(self._log_dir.glob("*.jpg"))
        excess = len(images) - MAX_SAVED_FALLBACKS
        for old in images[: max(0, excess)]:
            try:
                old.unlink()
                old.with_suffix(".json").unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not prune %s: %s", old.name, exc)


__all__ = [
    "ClaudeVision",
    "VisionReading",
    "crop_board",
    "encode_jpeg",
    "MODEL",
    "LOG_DIR",
]
