"""Calibration tool for screen regions and card templates.

Run from the project root:
    python tools/calibrate.py --grab
        Connects to the phone, saves logs/calibration_frame.png, and writes
        logs/calibration_preview.png. The preview draws every region from
        config/rois.json and the card boxes that find_card_slots() detects in the
        hand, table, and discard regions, each with its rank/suit corner box.

    python tools/calibrate.py --slice-hand AS KH 10D 7C 2S
        Reads logs/calibration_frame.png, detects the hand cards with find_card_slots(),
        and saves the rank/suit corner of each occupied card as
        config/templates/<CARD>.png. Card names must be listed left to right, one per
        occupied card.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture.stream_reader import Frame, StreamConfig, StreamReader  # noqa: E402
from src.vision.detector import (  # noqa: E402
    CARD_RE,
    PRESENCE_MIN_STD,
    ROIS_PATH,
    TEMPLATES_DIR,
    Bounds,
    Layout,
    PixelRect,
    Region,
    find_card_slots,
    load_layout,
)

LOGS_DIR = PROJECT_ROOT / "logs"
FRAME_PATH = LOGS_DIR / "calibration_frame.png"
PREVIEW_PATH = LOGS_DIR / "calibration_preview.png"
FRAME_WAIT_S = 15.0
FRAME_POLL_S = 0.1

FONT = cv2.FONT_HERSHEY_SIMPLEX
REGION_COLORS: dict[str, tuple[int, int, int]] = {
    "hand": (0, 200, 0),
    "table": (255, 128, 0),
    "discard": (0, 0, 255),
    "turn_indicator": (0, 255, 255),
    "seat_badges": (255, 0, 255),
}
CARD_COLORS: dict[str, tuple[int, int, int]] = {
    "hand": (0, 255, 120),
    "table": (255, 200, 80),
    "discard": (80, 80, 255),
}
DEFAULT_COLOR = (200, 200, 200)
CORNER_COLOR = (255, 255, 255)
DETECTED_CARD_REGIONS = ("hand", "table", "discard")


def pixel_rect(bounds: Bounds, width: int, height: int) -> PixelRect:
    x1, y1, x2, y2 = bounds
    px1 = max(0, int(round(x1 * width)))
    py1 = max(0, int(round(y1 * height)))
    px2 = min(width, int(round(x2 * width)))
    py2 = min(height, int(round(y2 * height)))
    return px1, py1, px2, py2


def corner_rect(corner: Bounds, card: PixelRect) -> PixelRect:
    cx1, cy1, cx2, cy2 = card
    card_w = cx2 - cx1
    card_h = cy2 - cy1
    return (
        cx1 + int(round(corner[0] * card_w)),
        cy1 + int(round(corner[1] * card_h)),
        cx1 + int(round(corner[2] * card_w)),
        cy1 + int(round(corner[3] * card_h)),
    )


def draw_label(
    image: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    color: tuple[int, int, int],
) -> None:
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, 0.6, 2)
    top = max(text_h + 4, anchor_y - 6)
    cv2.rectangle(
        image,
        (anchor_x, top - text_h - 4),
        (anchor_x + text_w + 6, top + baseline),
        color,
        -1,
    )
    cv2.putText(
        image,
        text,
        (anchor_x + 3, top),
        FONT,
        0.6,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def draw_preview(frame: np.ndarray, layout: Layout) -> np.ndarray:
    preview = frame.copy()
    height, width = preview.shape[:2]

    for name, region in layout.regions.items():
        color = REGION_COLORS.get(name, DEFAULT_COLOR)
        rect = pixel_rect(region.bounds, width, height)
        x1, y1, x2, y2 = rect
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 3)
        draw_label(
            preview,
            f"{name} ({region.layout}, max {region.max_cards})",
            x1,
            y1,
            color,
        )

    for name in DETECTED_CARD_REGIONS:
        region = layout.regions.get(name)
        if region is None:
            continue
        card_color = CARD_COLORS.get(name, DEFAULT_COLOR)
        cards = find_card_slots(frame, region, width, height)
        for index, card in enumerate(cards):
            cx1, cy1, cx2, cy2 = card
            cv2.rectangle(preview, (cx1, cy1), (cx2, cy2), card_color, 2)
            cv2.putText(
                preview,
                f"{name}{index}",
                (cx1 + 3, cy1 + 16),
                FONT,
                0.45,
                card_color,
                1,
                cv2.LINE_AA,
            )
            kx1, ky1, kx2, ky2 = corner_rect(layout.card_corner, card)
            cv2.rectangle(preview, (kx1, ky1), (kx2, ky2), CORNER_COLOR, 2)

    return preview


async def wait_for_frame(reader: StreamReader, timeout_s: float) -> Frame:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        frame = reader.latest()
        if frame is not None:
            return frame
        await asyncio.sleep(FRAME_POLL_S)
    raise TimeoutError(f"No frame received within {timeout_s:.0f} s")


async def grab() -> int:
    try:
        layout = load_layout()
    except (OSError, ValueError, KeyError) as exc:
        print(f"Could not load {ROIS_PATH}: {exc}")
        return 1

    try:
        config = StreamConfig.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 1

    reader = StreamReader(config)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        await asyncio.to_thread(reader.start)
        frame = await wait_for_frame(reader, FRAME_WAIT_S)
    except (RuntimeError, TimeoutError) as exc:
        print(f"Could not grab a frame: {exc}")
        return 1
    finally:
        await asyncio.to_thread(reader.stop)

    if not cv2.imwrite(str(FRAME_PATH), frame.image):
        print(f"Could not write {FRAME_PATH}")
        return 1

    preview = draw_preview(frame.image, layout)
    if not cv2.imwrite(str(PREVIEW_PATH), preview):
        print(f"Could not write {PREVIEW_PATH}")
        return 1

    height, width = frame.image.shape[:2]
    print(f"Frame size: {width}x{height}")
    for name in DETECTED_CARD_REGIONS:
        region = layout.regions.get(name)
        if region is None:
            continue
        cards = find_card_slots(frame.image, region, width, height)
        print(f"{name}: {len(cards)} card box(es) detected")
    print(f"Saved raw frame:   {FRAME_PATH}")
    print(f"Saved preview:     {PREVIEW_PATH}")
    return 0


def slice_hand(names: list[str]) -> int:
    if not FRAME_PATH.is_file():
        print(f"{FRAME_PATH} does not exist. Run with --grab first.")
        return 1

    frame = cv2.imread(str(FRAME_PATH), cv2.IMREAD_COLOR)
    if frame is None:
        print(f"Could not read {FRAME_PATH}")
        return 1

    cards_to_name: list[str] = []
    for raw in names:
        code = raw.strip().upper()
        if not CARD_RE.match(code):
            print(f"Invalid card code: {raw}")
            return 1
        if code in cards_to_name:
            print(f"Duplicate card code: {code}")
            return 1
        cards_to_name.append(code)

    try:
        layout = load_layout()
    except (OSError, ValueError, KeyError) as exc:
        print(f"Could not load {ROIS_PATH}: {exc}")
        return 1

    region: Optional[Region] = layout.regions.get("hand")
    if region is None:
        print("rois.json has no 'hand' region")
        return 1

    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected = find_card_slots(frame, region, width, height)
    if not detected:
        print("No hand cards detected in the hand region. Check the hand bounds in config/rois.json.")
        return 1

    occupied: list[tuple[int, np.ndarray]] = []
    for index, card in enumerate(detected):
        kx1, ky1, kx2, ky2 = corner_rect(layout.card_corner, card)
        crop = gray[ky1:ky2, kx1:kx2]
        if crop.size == 0:
            print(f"card {index:2d}: empty corner crop, skipped")
            continue
        spread = float(crop.std())
        is_card = spread >= PRESENCE_MIN_STD
        label = "card" if is_card else "blank"
        print(f"card {index:2d} at x {card[0]}-{card[2]}: spread {spread:6.1f}  {label}")
        if is_card:
            occupied.append((index, crop))

    if len(occupied) != len(cards_to_name):
        print(
            f"Found {len(occupied)} occupied cards but {len(cards_to_name)} card names. "
            "Pass one name per occupied card, left to right, or recalibrate the hand region."
        )
        return 1

    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    for (index, crop), code in zip(occupied, cards_to_name):
        path = TEMPLATES_DIR / f"{code}.png"
        if not cv2.imwrite(str(path), crop):
            print(f"Could not write {path}")
            return 1
        print(f"Saved card {index:2d} as {path}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser(description="Calibrate screen regions and card templates")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--grab",
        action="store_true",
        help="grab a frame from the phone and draw the regions and card preview",
    )
    mode.add_argument(
        "--slice-hand",
        nargs="+",
        metavar="CARD",
        help="save hand card corners as templates, listed left to right (for example AS KH 10D)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level="WARNING", format="%(levelname)s %(name)s: %(message)s")

    if args.grab:
        return asyncio.run(grab())
    return slice_hand(args.slice_hand)


if __name__ == "__main__":
    sys.exit(main())
