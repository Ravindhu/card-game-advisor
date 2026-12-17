"""OpenCV perception layer.

Reads the observed game state from one phone frame:
- Skips matching when the frame is static compared with the last processed frame.
- Splits card regions into slots and matches each rank/suit corner against templates
  at several scales.
- Returns an ObservedState whose confidence is the lowest per-card match score,
  so that a single unreadable card lowers confidence and can trigger the vision fallback.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROIS_PATH = PROJECT_ROOT / "config" / "rois.json"
TEMPLATES_DIR = PROJECT_ROOT / "config" / "templates"

CARD_RE = re.compile(r"^(10|[2-9JQKA])[SHDC]$")
CARD_REGIONS = ("hand", "table", "discard")
REQUIRED_REGIONS = ("hand", "table", "discard", "turn_indicator", "seat_badges")
VALID_LAYOUTS = ("horizontal_row", "single")

MATCH_SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
MATCH_MIN_SCORE = 0.80
PRESENCE_MIN_STD = 20.0

SEAT_COUNT = 4
LOCAL_SEAT = 0
HIGHLIGHT_MIN_SATURATION = 120
HIGHLIGHT_MIN_VALUE = 150
TURN_HIGHLIGHT_MIN_FRACTION = 0.02
SEAT_HIGHLIGHT_MIN_FRACTION = 0.02

Bounds = tuple[float, float, float, float]
PixelRect = tuple[int, int, int, int]


@dataclass(frozen=True)
class ObservedState:
    """Vision output. Matches the ObservedState contract in the implementation guide."""

    timestamp_ms: int
    confidence: float
    is_my_turn: bool
    my_hand: list[str]
    table_cards: list[str]
    discard_top: Optional[str]
    active_seat: Optional[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_ms": self.timestamp_ms,
            "confidence": self.confidence,
            "is_my_turn": self.is_my_turn,
            "my_hand": list(self.my_hand),
            "table_cards": list(self.table_cards),
            "discard_top": self.discard_top,
            "active_seat": self.active_seat,
        }


@dataclass(frozen=True)
class DetectionResult:
    state: ObservedState
    skipped: bool


@dataclass(frozen=True)
class Region:
    name: str
    bounds: Bounds
    layout: str
    max_cards: int


@dataclass(frozen=True)
class Layout:
    regions: dict[str, Region]
    card_corner: Bounds
    diff_threshold: float


def _validate_bounds(name: str, raw: Any) -> Bounds:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError(f"{name}: bounds must be a list of four numbers")
    x1, y1, x2, y2 = (float(v) for v in raw)
    if not all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
        raise ValueError(f"{name}: bounds must be between 0.0 and 1.0")
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"{name}: bounds must satisfy x1 < x2 and y1 < y2")
    return (x1, y1, x2, y2)


def load_layout(path: Path = ROIS_PATH) -> Layout:
    raw = json.loads(path.read_text(encoding="utf-8"))

    regions: dict[str, Region] = {}
    for name, spec in raw["regions"].items():
        layout = str(spec.get("layout", "single"))
        if layout not in VALID_LAYOUTS:
            raise ValueError(f"{name}: unknown layout '{layout}'")
        max_cards = int(spec.get("max_cards", 1))
        if name in CARD_REGIONS and max_cards < 1:
            raise ValueError(f"{name}: max_cards must be at least 1")
        regions[name] = Region(
            name=name,
            bounds=_validate_bounds(name, spec["bounds"]),
            layout=layout,
            max_cards=max_cards,
        )

    missing = [name for name in REQUIRED_REGIONS if name not in regions]
    if missing:
        raise ValueError(f"rois.json is missing required regions: {', '.join(missing)}")

    card_corner = _validate_bounds("card_corner", raw["card_corner"]["bounds"])
    diff_threshold = float(raw["static_frame"]["diff_threshold"])
    if diff_threshold < 0:
        raise ValueError("static_frame.diff_threshold must not be negative")

    return Layout(regions=regions, card_corner=card_corner, diff_threshold=diff_threshold)


class TemplateBank:
    """Grayscale rank/suit templates, pre-resized to every match scale."""

    def __init__(self, entries: list[tuple[str, np.ndarray]]) -> None:
        if not entries:
            raise RuntimeError("No usable card templates were loaded")
        self._entries = entries

    @property
    def card_count(self) -> int:
        return len({code for code, _ in self._entries})

    @classmethod
    def load(cls, directory: Path = TEMPLATES_DIR) -> "TemplateBank":
        if not directory.is_dir():
            raise RuntimeError(f"Template directory not found: {directory}")

        entries: list[tuple[str, np.ndarray]] = []
        for path in sorted(directory.glob("*.png")):
            code = path.stem.upper()
            if not CARD_RE.match(code):
                logger.warning("Skipping template with invalid name: %s", path.name)
                continue
            base = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if base is None:
                logger.warning("Could not read template image: %s", path.name)
                continue
            for scale in MATCH_SCALES:
                width = max(2, int(round(base.shape[1] * scale)))
                height = max(2, int(round(base.shape[0] * scale)))
                interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                scaled = cv2.resize(base, (width, height), interpolation=interpolation)
                entries.append((code, scaled))

        if not entries:
            raise RuntimeError(f"No valid card templates found in {directory}")
        return cls(entries)

    def match(self, gray_crop: np.ndarray) -> tuple[Optional[str], float]:
        """Return (best_code, best_score). best_code is None if no template fits the crop."""
        crop_h, crop_w = gray_crop.shape[:2]
        best_code: Optional[str] = None
        best_score = -1.0
        for code, template in self._entries:
            tmpl_h, tmpl_w = template.shape[:2]
            if tmpl_h > crop_h or tmpl_w > crop_w:
                continue
            result = cv2.matchTemplate(gray_crop, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            if max_val > best_score:
                best_score = float(max_val)
                best_code = code
        if best_code is None:
            return None, 0.0
        return best_code, max(0.0, best_score)


def _pixel_rect(bounds: Bounds, width: int, height: int) -> PixelRect:
    x1, y1, x2, y2 = bounds
    px1 = max(0, int(round(x1 * width)))
    py1 = max(0, int(round(y1 * height)))
    px2 = min(width, int(round(x2 * width)))
    py2 = min(height, int(round(y2 * height)))
    return px1, py1, px2, py2


def _slots(region: Region, rect: PixelRect) -> list[PixelRect]:
    x1, y1, x2, y2 = rect
    if region.layout == "single" or region.max_cards <= 1:
        return [rect]
    slot_width = (x2 - x1) / region.max_cards
    return [
        (
            int(round(x1 + i * slot_width)),
            y1,
            int(round(x1 + (i + 1) * slot_width)),
            y2,
        )
        for i in range(region.max_cards)
    ]


def _corner_rect(corner: Bounds, slot: PixelRect) -> PixelRect:
    sx1, sy1, sx2, sy2 = slot
    slot_w = sx2 - sx1
    slot_h = sy2 - sy1
    return (
        sx1 + int(round(corner[0] * slot_w)),
        sy1 + int(round(corner[1] * slot_h)),
        sx1 + int(round(corner[2] * slot_w)),
        sy1 + int(round(corner[3] * slot_h)),
    )


def _highlight_fraction(bgr_crop: np.ndarray) -> float:
    if bgr_crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 1] >= HIGHLIGHT_MIN_SATURATION) & (hsv[..., 2] >= HIGHLIGHT_MIN_VALUE)
    return float(np.count_nonzero(mask)) / float(mask.size)


class CardDetector:
    """Reads one phone frame into an ObservedState."""

    def __init__(self, layout: Layout, bank: TemplateBank) -> None:
        self._layout = layout
        self._bank = bank
        self._prev_gray: dict[str, np.ndarray] = {}
        self._last_state: Optional[ObservedState] = None

    @classmethod
    def from_disk(cls) -> "CardDetector":
        return cls(load_layout(), TemplateBank.load())

    @property
    def template_count(self) -> int:
        return self._bank.card_count

    def reset(self) -> None:
        """Forget the previous frame. Call after a stream restart or a hard state snap."""
        self._prev_gray = {}
        self._last_state = None

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> DetectionResult:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise ValueError("frame must be a uint8 BGR image with three channels")

        height, width = frame_bgr.shape[:2]
        rects = {
            name: _pixel_rect(region.bounds, width, height)
            for name, region in self._layout.regions.items()
        }
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        region_gray = {
            name: gray_full[y1:y2, x1:x2] for name, (x1, y1, x2, y2) in rects.items()
        }

        if self._last_state is not None and self._is_static(region_gray):
            return DetectionResult(state=self._last_state, skipped=True)

        self._prev_gray = region_gray

        hand, hand_scores = self._read_row("hand", rects, gray_full)
        table, table_scores = self._read_row("table", rects, gray_full)
        discard, discard_scores = self._read_row("discard", rects, gray_full)

        scores = hand_scores + table_scores + discard_scores
        confidence = round(min(scores), 3) if scores else 0.0

        turn_active = _highlight_fraction(frame_bgr[slice_rect(rects["turn_indicator"])]) >= (
            TURN_HIGHLIGHT_MIN_FRACTION
        )
        active_seat = self._active_seat(frame_bgr, rects["seat_badges"]) if turn_active else None

        state = ObservedState(
            timestamp_ms=timestamp_ms if timestamp_ms is not None else int(time.time() * 1000),
            confidence=confidence,
            is_my_turn=active_seat == LOCAL_SEAT,
            my_hand=hand,
            table_cards=table,
            discard_top=discard[0] if discard else None,
            active_seat=active_seat,
        )
        self._last_state = state
        return DetectionResult(state=state, skipped=False)

    def _is_static(self, region_gray: dict[str, np.ndarray]) -> bool:
        if not self._prev_gray:
            return False
        for name, gray in region_gray.items():
            prev = self._prev_gray.get(name)
            if prev is None or prev.shape != gray.shape or gray.size == 0:
                return False
            if float(cv2.absdiff(gray, prev).mean()) >= self._layout.diff_threshold:
                return False
        return True

    def _read_row(
        self,
        name: str,
        rects: dict[str, PixelRect],
        gray_full: np.ndarray,
    ) -> tuple[list[str], list[float]]:
        region = self._layout.regions[name]
        cards: list[str] = []
        scores: list[float] = []
        for slot in _slots(region, rects[name]):
            corner = _corner_rect(self._layout.card_corner, slot)
            read = self._read_slot(gray_full, corner)
            if read is None:
                continue
            code, score = read
            scores.append(score)
            if code is not None and score >= MATCH_MIN_SCORE:
                cards.append(code)
        return cards, scores

    def _read_slot(
        self,
        gray_full: np.ndarray,
        corner: PixelRect,
    ) -> Optional[tuple[Optional[str], float]]:
        x1, y1, x2, y2 = corner
        crop = gray_full[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        if float(crop.std()) < PRESENCE_MIN_STD:
            return None
        return self._bank.match(crop)

    def _active_seat(self, frame_bgr: np.ndarray, rect: PixelRect) -> Optional[int]:
        x1, y1, x2, y2 = rect
        segment_width = (x2 - x1) / SEAT_COUNT
        fractions: list[float] = []
        for i in range(SEAT_COUNT):
            sx1 = int(round(x1 + i * segment_width))
            sx2 = int(round(x1 + (i + 1) * segment_width))
            fractions.append(_highlight_fraction(frame_bgr[y1:y2, sx1:sx2]))
        best = max(range(SEAT_COUNT), key=lambda index: fractions[index])
        if fractions[best] < SEAT_HIGHLIGHT_MIN_FRACTION:
            return None
        return best


def slice_rect(rect: PixelRect) -> tuple[slice, slice]:
    x1, y1, x2, y2 = rect
    return slice(y1, y2), slice(x1, x2)


__all__ = [
    "ObservedState",
    "DetectionResult",
    "Layout",
    "Region",
    "TemplateBank",
    "CardDetector",
    "load_layout",
]
