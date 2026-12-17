"""FastAPI entrypoint for the card game advisor.

Run from the project root:
    python -m src.main          live mode: phone stream, ADB watchdog, dashboard
    python -m src.main --demo   demo mode: sample board, solver and Claude states
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.capture.adb_watchdog import AdbWatchdog, WatchdogConfig
from src.capture.stream_reader import StreamConfig, StreamReader
from src.server.ws_manager import (
    CLIENT_MSG_MANUAL_OVERRIDE,
    ConnectionManager,
    register_websocket_route,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "src" / "server" / "static"
INDEX_PATH = STATIC_DIR / "index.html"

CARD_PATTERN = re.compile(r"^(10|[2-9JQKA])[SHDC]$")
OVERRIDE_ACTIONS = ("set", "remove")
OVERRIDE_ZONES = ("my_hand", "table_cards", "discard_top")

STREAM_STALL_S = 2.0
MONITOR_INTERVAL_S = 2.0
SHUTDOWN_TIMEOUT_S = 5.0
DEMO_SOLVER_DELAY_S = 0.1
DEMO_ADVICE_DELAY_S = 0.9
DEMO_TURN_INTERVAL_S = 6.0

logger = logging.getLogger("advisor")


@dataclass
class BoardState:
    my_hand: list[str] = field(default_factory=list)
    table_cards: list[str] = field(default_factory=list)
    discard_top: Optional[str] = None
    active_seat: Optional[int] = None
    is_my_turn: Optional[bool] = None
    unseen_count: Optional[int] = None

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


class AdvisorState:
    """Holds the current board and applies manual overrides from the dashboard."""

    def __init__(self) -> None:
        self.board = BoardState()
        self._lock = asyncio.Lock()
        self._manager: Optional[ConnectionManager] = None

    def bind(self, manager: ConnectionManager) -> None:
        self._manager = manager

    @property
    def manager(self) -> ConnectionManager:
        if self._manager is None:
            raise RuntimeError("AdvisorState is not bound to a ConnectionManager")
        return self._manager

    async def replace_board(self, data: dict[str, Any]) -> None:
        async with self._lock:
            self.board = BoardState(**data)
            payload = self.board.to_payload()
        await self.manager.push_board_state(payload)

    async def handle_client_message(self, message: dict[str, Any]) -> None:
        if message.get("type") != CLIENT_MSG_MANUAL_OVERRIDE:
            logger.debug("Ignoring unknown client message type %r", message.get("type"))
            return

        action = message.get("action")
        zone = message.get("zone")
        raw_card = message.get("card")

        if action not in OVERRIDE_ACTIONS or zone not in OVERRIDE_ZONES:
            await self.manager.push_status("error", "Invalid card override request")
            return

        card: Optional[str] = None
        if raw_card not in (None, ""):
            card = str(raw_card).strip().upper()
            if not CARD_PATTERN.match(card):
                await self.manager.push_status("error", f"Invalid card: {raw_card}")
                return

        if action == "set" and card is None:
            await self.manager.push_status("error", "A card is required to set a card")
            return

        async with self._lock:
            self._apply_override(action, zone, card)
            payload = self.board.to_payload()

        logger.info("Manual override: %s %s in %s", action, card or "all", zone)
        await self.manager.push_board_state(payload)

    def _apply_override(self, action: str, zone: str, card: Optional[str]) -> None:
        if zone == "discard_top":
            if action == "set":
                self.board.discard_top = card
            elif card is None or self.board.discard_top == card:
                self.board.discard_top = None
            return

        target = self.board.my_hand if zone == "my_hand" else self.board.table_cards
        if action == "set":
            if card not in target:
                target.append(card)  # type: ignore[arg-type]
            return

        if card is None:
            target.clear()
        elif card in target:
            target.remove(card)


DEMO_SCENARIOS: list[dict[str, Any]] = [
    {
        "board": {
            "my_hand": ["AS", "KH", "10D", "7C", "2S"],
            "table_cards": ["9S", "JS"],
            "discard_top": "4H",
            "active_seat": 0,
            "is_my_turn": True,
            "unseen_count": 31,
        },
        "solver_top": [
            {"move": "AS", "win_prob": 0.684, "ev": 1.42},
            {"move": "2S", "win_prob": 0.512, "ev": 0.85},
            {"move": "10D", "win_prob": 0.447, "ev": 0.41},
        ],
        "advice": {
            "recommended_move": "AS",
            "reason": "Wins the trick now and strips the opponents' remaining spades while keeping KH.",
            "risk_warning": "If seat 2 is void in spades, they may trump. Safe here because trumps are not active.",
            "fallback": False,
        },
    },
    {
        "board": {
            "my_hand": ["QH", "8D", "3C"],
            "table_cards": ["KH"],
            "discard_top": "6S",
            "active_seat": 2,
            "is_my_turn": True,
            "unseen_count": 24,
        },
        "solver_top": [
            {"move": "QH", "win_prob": 0.611, "ev": 1.08},
            {"move": "3C", "win_prob": 0.442, "ev": 0.37},
        ],
        "advice": {
            "recommended_move": "QH",
            "reason": "Follows the lead suit and stays above the king on the table.",
            "risk_warning": None,
            "fallback": False,
        },
    },
    {
        "board": {
            "my_hand": ["8D", "3C"],
            "table_cards": [],
            "discard_top": None,
            "active_seat": 1,
            "is_my_turn": True,
            "unseen_count": 18,
        },
        "solver_top": [
            {"move": "8D", "win_prob": 0.538, "ev": 0.66},
            {"move": "3C", "win_prob": 0.402, "ev": 0.21},
        ],
        "advice": {
            "recommended_move": "8D",
            "reason": "The suggested move was not legal, so the solver's top move is shown.",
            "risk_warning": None,
            "fallback": True,
        },
    },
]


async def sleep_or_stop(stop: asyncio.Event, seconds: float) -> bool:
    """Sleep for `seconds`. Returns True if the stop event was set during the wait."""
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
        return True
    except asyncio.TimeoutError:
        return False


async def run_demo(
    manager: ConnectionManager,
    advisor: AdvisorState,
    stop: asyncio.Event,
) -> None:
    await manager.push_status("demo", "Showing sample data; no phone is connected")
    index = 0
    while not stop.is_set():
        scenario = DEMO_SCENARIOS[index % len(DEMO_SCENARIOS)]
        index += 1

        await advisor.replace_board(scenario["board"])
        if await sleep_or_stop(stop, DEMO_SOLVER_DELAY_S):
            break

        await manager.push_solver_top(scenario["solver_top"])
        if await sleep_or_stop(stop, DEMO_ADVICE_DELAY_S - DEMO_SOLVER_DELAY_S):
            break

        await manager.push_claude_advice(scenario["advice"])
        if await sleep_or_stop(stop, DEMO_TURN_INTERVAL_S):
            break


def describe_stream(reader: StreamReader) -> tuple[str, str]:
    if not reader.is_running:
        return "stopped", "scrcpy is not running; the watchdog will restart it"
    frame = reader.latest()
    if frame is None:
        return "waiting_for_frames", "scrcpy is running; waiting for the first frame"
    age = time.monotonic() - frame.captured_at
    if age > STREAM_STALL_S:
        return "stalled", f"last frame {age:.1f} s ago"
    return "streaming", "receiving frames"


async def monitor_stream(
    reader: StreamReader,
    manager: ConnectionManager,
    stop: asyncio.Event,
) -> None:
    last_state: Optional[str] = None
    while not stop.is_set():
        state, detail = describe_stream(reader)
        if state != last_state:
            last_state = state
            await manager.push_status(state, detail)
        if await sleep_or_stop(stop, MONITOR_INTERVAL_S):
            break


def create_app(demo: bool) -> FastAPI:
    if not INDEX_PATH.is_file():
        raise RuntimeError(f"Dashboard page not found at {INDEX_PATH}")

    advisor = AdvisorState()
    manager = ConnectionManager(on_client_message=advisor.handle_client_message)
    advisor.bind(manager)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        stop = asyncio.Event()
        tasks: list[asyncio.Task[None]] = []
        reader: Optional[StreamReader] = None

        if demo:
            logger.info("Starting in demo mode; no phone or stream is used")
            tasks.append(
                asyncio.create_task(run_demo(manager, advisor, stop), name="demo-loop")
            )
        else:
            reader = StreamReader(StreamConfig.from_env())
            watchdog = AdbWatchdog(
                WatchdogConfig.from_env(),
                reader.last_frame_at,
                reader.restart,
            )
            try:
                await asyncio.to_thread(reader.start)
            except RuntimeError as exc:
                logger.error("Could not start scrcpy: %s", exc)
                await manager.push_status("error", str(exc))
            tasks.append(
                asyncio.create_task(watchdog.run(stop), name="adb-watchdog")
            )
            tasks.append(
                asyncio.create_task(
                    monitor_stream(reader, manager, stop), name="stream-monitor"
                )
            )

        try:
            yield
        finally:
            stop.set()
            if tasks:
                _, pending = await asyncio.wait(tasks, timeout=SHUTDOWN_TIMEOUT_S)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            if reader is not None:
                await asyncio.to_thread(reader.stop)
            logger.info("Advisor stopped")

    app = FastAPI(title="Card Game Advisor", lifespan=lifespan)
    register_websocket_route(app, manager)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(INDEX_PATH, media_type="text/html")

    @app.get("/health", include_in_schema=False)
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "mode": "demo" if demo else "live",
                "clients": manager.client_count,
            }
        )

    return app


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Card game advisor server")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="push sample board, solver and Claude states without a phone",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args(argv)

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    demo = args.demo or os.getenv("DEMO_MODE", "").strip().lower() in {"1", "true", "yes"}
    host = os.getenv("DASHBOARD_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.getenv("DASHBOARD_PORT", "8000").strip())

    app = create_app(demo=demo)
    logger.info("Dashboard at http://%s:%d (%s mode)", host, port, "demo" if demo else "live")
    uvicorn.run(app, host=host, port=port, log_level=log_level.lower())


if __name__ == "__main__":
    main()
