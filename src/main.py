"""FastAPI entrypoint and live advisor pipeline for the card game advisor.

Run from the project root:
    python -m src.main          live mode: phone stream, detection, belief, solver, Claude
    python -m src.main --demo   demo mode: sample board, solver and Claude states

Live pipeline, per frame:
1. Poll the newest frame from StreamReader and skip sequences already processed.
2. Run CardDetector on the frame and feed the ObservedState to StateReconciler.
3. On LOW_CONFIDENCE, run ClaudeVision in the background. Its readings go back
   through the reconciler.
4. On confirmed changes, update the public game state, the voids, and the BeliefState,
   then push board_state, including the unseen card list with copy counts.
5. On the local player's turn, run the solver in a thread (push solver_top), then ask
   ClaudeBrain for advice (push claude_advice). A board change cancels stale work.

Rummy has no tricks. Its discards are recorded as known cards, and its decision state
is built from the hand, the discard top and the unseen stock.

The dashboard can switch games at any time with a switch_game message. The switch
replaces the ruleset, solver and reconciler limits, clears the tracked state, and
pushes a game message with the new game's layout.

Manual overrides from the dashboard can also save the corresponding card corner as a
template and reload the template bank, so a correction improves later recognition.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
import re
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.advisor.claude_brain import AdvisorContext, ClaudeBrain
from src.capture.adb_watchdog import AdbWatchdog, WatchdogConfig
from src.capture.stream_reader import StreamConfig, StreamReader
from src.engine.base_rules import (
    SUITS,
    Card,
    GameState,
    Phase,
    RuleSet,
    TrickEntry,
    standard_deck,
    suit_of,
)
from src.engine.belief_state import BeliefState
from src.engine.games import available_games, get_ruleset
from src.engine.games.rummy import DRAWN_KEY, PICKED_KEY
from src.engine.reconciler import EventType, GameEvent, StateReconciler
from src.server.ws_manager import (
    CLIENT_MSG_MANUAL_OVERRIDE,
    ConnectionManager,
    register_websocket_route,
)
from src.solver.ismcts import DEFAULT_BUDGET_MS, ISMCTSSolver
from src.vision.claude_vision import ClaudeVision
from src.vision.detector import CardDetector, ObservedState, save_slot_template

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "src" / "server" / "static"
INDEX_PATH = STATIC_DIR / "index.html"

CARD_PATTERN = re.compile(r"^(?:(10|[2-9JQKA])[SHDC]|PJ)$")
OVERRIDE_ACTIONS = ("set", "remove")
OVERRIDE_ZONES = ("my_hand", "table_cards", "discard_top")
ZONE_TO_REGION = {"my_hand": "hand", "table_cards": "table", "discard_top": "discard"}
MAX_SLOT_INDEX = 12

CLIENT_MSG_SWITCH_GAME = "switch_game"
MSG_GAME = "game"
RUMMY_NAME = "rummy"

GAME_LABELS: dict[str, str] = {
    "callbreak": "Callbreak",
    "spades": "Partnership Spades",
    "29": "28/29 (Twenty-Nine)",
    "rummy": "13-Card Indian Rummy",
}

DEFAULT_MY_SEAT = 0
POLL_INTERVAL_S = 1.0 / 15.0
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
        return {
            "my_hand": list(self.my_hand),
            "table_cards": list(self.table_cards),
            "discard_top": self.discard_top,
            "active_seat": self.active_seat,
            "is_my_turn": self.is_my_turn,
            "unseen_count": self.unseen_count,
            "unseen_cards": None,
        }


@dataclass(frozen=True)
class OverrideRequest:
    action: str
    zone: str
    card: Optional[str]
    slot_index: Optional[int]
    save_template: bool


def game_info(ruleset: RuleSet) -> dict[str, Any]:
    """Layout and rules summary the dashboard needs to draw the matrix."""
    return {
        "name": ruleset.name,
        "label": GAME_LABELS.get(ruleset.name, ruleset.name),
        "ranks": list(ruleset.ranks),
        "suits": list(SUITS),
        "deck_copies": ruleset.deck_copies,
        "deck_size": len(ruleset.deck()),
        "hand_size": ruleset.hand_size,
        "max_hand_size": ruleset.max_hand_size,
        "uses_jokers": ruleset.uses_jokers,
        "joker_count": ruleset.joker_count if ruleset.uses_jokers else 0,
        "games": list(available_games()),
    }


def board_from_scenario(data: dict[str, Any]) -> BoardState:
    return BoardState(
        my_hand=list(data.get("my_hand", [])),
        table_cards=list(data.get("table_cards", [])),
        discard_top=data.get("discard_top"),
        active_seat=data.get("active_seat"),
        is_my_turn=data.get("is_my_turn"),
    )


def demo_unseen_cards(board: BoardState) -> list[str]:
    """Cards not held by the local player and not on the table or discard pile."""
    known = set(board.my_hand) | set(board.table_cards)
    if board.discard_top:
        known.add(board.discard_top)
    return sorted(set(standard_deck()) - known)


def demo_payload(board: BoardState) -> dict[str, Any]:
    """Board payload for demo mode, with the unseen list derived from the board."""
    unseen = demo_unseen_cards(board)
    payload = board.to_payload()
    payload["unseen_cards"] = unseen
    payload["unseen_count"] = len(unseen)
    return payload


def parse_override(message: dict[str, Any]) -> OverrideRequest:
    action = message.get("action")
    zone = message.get("zone")
    if action not in OVERRIDE_ACTIONS or zone not in OVERRIDE_ZONES:
        raise ValueError("Invalid card override request")

    card: Optional[str] = None
    raw_card = message.get("card")
    if raw_card not in (None, ""):
        card = str(raw_card).strip().upper()
        if not CARD_PATTERN.match(card):
            raise ValueError(f"Invalid card: {raw_card}")

    if action == "set" and card is None:
        raise ValueError("A card is required to set a card")

    slot_index: Optional[int] = None
    raw_slot = message.get("slot_index")
    if raw_slot is not None:
        if isinstance(raw_slot, bool) or not isinstance(raw_slot, int):
            raise ValueError("slot_index must be a whole number or null")
        if not 0 <= raw_slot <= MAX_SLOT_INDEX:
            raise ValueError(f"slot_index must be between 0 and {MAX_SLOT_INDEX}")
        slot_index = raw_slot

    return OverrideRequest(
        action=action,
        zone=zone,
        card=card,
        slot_index=slot_index,
        save_template=bool(message.get("save_template", False)),
    )


def parse_switch_game(message: dict[str, Any]) -> str:
    name = str(message.get("game", "")).strip().lower()
    if name not in available_games():
        raise ValueError(
            f"Unknown game '{name}'. Supported games: {', '.join(available_games())}"
        )
    return name


def apply_override(board: BoardState, request: OverrideRequest) -> None:
    card = request.card
    if request.zone == "discard_top":
        if request.action == "set":
            board.discard_top = card
        elif card is None or board.discard_top == card:
            board.discard_top = None
        return

    target = board.my_hand if request.zone == "my_hand" else board.table_cards
    if request.action == "set":
        assert card is not None
        if card not in target:
            target.append(card)
        return

    if card is None:
        target.clear()
    elif card in target:
        target.remove(card)


def fresh_public_state(ruleset: RuleSet, to_move: int) -> GameState:
    seats = ruleset.seat_count
    return GameState(
        phase=Phase.PLAYING,
        to_move=to_move,
        hands=((),) * seats,
        trick=(),
        trick_leader=to_move,
        tricks_taken=(0,) * seats,
        bids=(None,) * seats,
        spades_broken=False,
        round_number=1,
        cumulative_scores=(0.0,) * seats,
    )


def advance_trick(ruleset: RuleSet, state: GameState, seat: int, card: Card) -> GameState:
    """Public state after `seat` plays `card`. Hands are not needed for this."""
    trick = state.trick + (TrickEntry(seat=seat, card=card),)
    if len(trick) < ruleset.seat_count:
        return replace(state, trick=trick, to_move=(seat + 1) % ruleset.seat_count)

    trump = getattr(ruleset, "TRUMP", None)
    winner = ruleset.trick_winner(trick, trump)
    taken = list(state.tricks_taken)
    taken[winner] += 1
    broken = state.spades_broken or (trump is not None and suit_of(card) == trump)
    return replace(
        state,
        trick=(),
        trick_leader=winner,
        to_move=winner,
        tricks_taken=tuple(taken),
        spades_broken=broken,
    )


async def sleep_or_stop(stop: asyncio.Event, seconds: float) -> bool:
    """Sleep for `seconds`. Returns True if the stop event was set during the wait."""
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
        return True
    except asyncio.TimeoutError:
        return False


class LivePipeline:
    """Turns phone frames into confirmed game state, advice, and dashboard pushes."""

    def __init__(
        self,
        manager: ConnectionManager,
        reader: StreamReader,
        ruleset: RuleSet,
        detector: CardDetector,
        reconciler: StateReconciler,
        vision: ClaudeVision,
        brain: ClaudeBrain,
        solver: ISMCTSSolver,
        my_seat: int,
    ) -> None:
        self._manager = manager
        self._reader = reader
        self._ruleset = ruleset
        self._detector = detector
        self._reconciler = reconciler
        self._vision = vision
        self._brain = brain
        self._solver = solver
        self._budget_ms = solver.budget_ms
        self._my_seat = my_seat

        self._board = BoardState()
        self._public = fresh_public_state(ruleset, my_seat)
        self._played: list[tuple[int, Card]] = []
        self._voids: dict[int, set[str]] = {}
        self._lock = asyncio.Lock()
        self._version = 0
        self._decision_task: Optional[asyncio.Task[None]] = None
        self._vision_tasks: set[asyncio.Task[None]] = set()
        self._last_seq = -1
        self._last_confirmed: Optional[ObservedState] = None

    @property
    def ruleset(self) -> RuleSet:
        return self._ruleset

    @property
    def _is_rummy(self) -> bool:
        return self._ruleset.name == RUMMY_NAME

    async def announce(self) -> None:
        """Send the active game and the current board to newly started clients."""
        await self._push_game_state()
        async with self._lock:
            await self._manager.push_board_state(self._board_payload())

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            frame = self._reader.latest()
            if frame is not None and frame.sequence != self._last_seq:
                self._last_seq = frame.sequence
                try:
                    await self._process_frame(frame.image)
                except Exception:
                    logger.exception("Frame processing failed")
            if await sleep_or_stop(stop, POLL_INTERVAL_S):
                break

    async def shutdown(self) -> None:
        self._cancel_decision()
        self._cancel_vision()
        if self._vision_tasks:
            await asyncio.gather(*self._vision_tasks, return_exceptions=True)

    async def handle_client_message(self, message: dict[str, Any]) -> None:
        kind = message.get("type")

        if kind == CLIENT_MSG_SWITCH_GAME:
            try:
                name = parse_switch_game(message)
            except ValueError as exc:
                await self._manager.push_status("error", str(exc))
                return
            await self._switch_game(name)
            return

        if kind != CLIENT_MSG_MANUAL_OVERRIDE:
            return

        try:
            request = parse_override(message)
        except ValueError as exc:
            await self._manager.push_status("error", str(exc))
            return

        async with self._lock:
            if (
                request.save_template
                and request.action == "set"
                and request.slot_index is not None
                and request.card is not None
            ):
                await self._save_template(request)
            apply_override(self._board, request)
            await self._refresh()

    async def _switch_game(self, name: str) -> None:
        try:
            ruleset = get_ruleset(name)
        except ValueError as exc:
            await self._manager.push_status("error", str(exc))
            return

        async with self._lock:
            if ruleset.name == self._ruleset.name:
                await self._push_game_state()
                return

            logger.info("Switching game: %s -> %s", self._ruleset.name, ruleset.name)
            self._cancel_decision()
            self._cancel_vision()

            self._ruleset = ruleset
            self._solver = ISMCTSSolver(ruleset, budget_ms=self._budget_ms)
            self._reconciler.configure_limits(ruleset.deck_copies, ruleset.max_hand_size)
            self._detector.reset()

            self._board = BoardState()
            self._public = fresh_public_state(ruleset, self._my_seat)
            self._played = []
            self._voids = {}
            self._last_confirmed = None
            self._version += 1

            await self._push_game_state()
            await self._manager.push_status(
                "game_switched", f"Now playing {GAME_LABELS.get(ruleset.name, ruleset.name)}"
            )
            await self._manager.push_board_state(self._board_payload())

    async def _push_game_state(self) -> None:
        await self._manager.broadcast(MSG_GAME, game_info(self._ruleset))

    async def _save_template(self, request: OverrideRequest) -> None:
        region = ZONE_TO_REGION[request.zone]
        frame = self._reader.latest()
        if frame is None:
            await self._manager.push_status(
                "error", "No live frame available; the template was not saved"
            )
            return

        assert request.card is not None
        assert request.slot_index is not None
        try:
            await asyncio.to_thread(
                save_slot_template,
                frame.image,
                self._detector.layout,
                region,
                request.slot_index,
                request.card,
            )
            loaded = await asyncio.to_thread(self._detector.reload_templates)
        except (ValueError, OSError, RuntimeError) as exc:
            logger.warning("Template save failed: %s", exc)
            await self._manager.push_status("error", f"Template not saved: {exc}")
            return

        await self._manager.push_status(
            "template_saved",
            f"Saved {request.card} from {region} slot {request.slot_index}; "
            f"{loaded} card code(s) loaded",
        )

    async def _process_frame(self, image: np.ndarray) -> None:
        ts = int(time.time() * 1000)
        result = await asyncio.to_thread(self._detector.detect, image, ts)
        if result.skipped:
            return
        async with self._lock:
            events = self._reconciler.process(result.state)
            await self._handle_events(events, image)

    async def _vision_read(self, event: GameEvent, image: np.ndarray) -> None:
        try:
            reading = await self._vision.handle_event(event, image)
        except Exception:
            logger.exception("Claude Vision fallback failed")
            return
        if reading is None:
            return
        async with self._lock:
            events = self._reconciler.process(reading.state)
            await self._handle_events(events, image)

    def _spawn_vision(self, event: GameEvent, image: np.ndarray) -> None:
        task = asyncio.create_task(self._vision_read(event, image), name="claude-vision")
        self._vision_tasks.add(task)
        task.add_done_callback(self._vision_tasks.discard)

    def _cancel_vision(self) -> None:
        for task in list(self._vision_tasks):
            task.cancel()

    async def _handle_events(self, events: list[GameEvent], image: np.ndarray) -> None:
        for event in events:
            if event.type == EventType.CARD_PLAYED:
                self._on_card_played(event)
            elif event.type == EventType.DISCARD_CHANGED and self._is_rummy:
                self._on_discard_changed(event)
            elif event.type == EventType.TURN_CHANGED:
                self._on_turn_changed(event)
            elif event.type in (EventType.STATE_INITIALIZED, EventType.STATE_SNAPPED):
                self._reset_tracking()
            elif event.type == EventType.LOW_CONFIDENCE:
                await self._manager.push_status(
                    "low_confidence", "Local recognition is unsure; asking Claude Vision"
                )
                self._spawn_vision(event, image)

        confirmed = self._reconciler.confirmed_state
        if confirmed is not None and confirmed is not self._last_confirmed:
            self._last_confirmed = confirmed
            self._sync_board(confirmed)
            await self._refresh()

    def _on_card_played(self, event: GameEvent) -> None:
        card = str(event.payload["card"])
        seat = event.payload.get("seat")
        if seat is None:
            seat = self._public.to_move

        if self._is_rummy:
            self._record_known(card, int(seat))
            return

        public = self._public
        if public.to_move != seat:
            public = replace(public, to_move=seat)

        if any(played_card == card for _, played_card in self._played):
            logger.warning("Ignoring repeated card play of %s", card)
            return

        next_state = advance_trick(self._ruleset, public, seat, card)
        inferred = self._ruleset.infer_voids(public, card, next_state)
        for void_seat, suits in inferred.items():
            self._voids.setdefault(void_seat, set()).update(suits)

        self._played.append((seat, card))
        self._public = next_state

        if len(self._played) >= len(self._ruleset.deck()):
            self._reset_tracking()

    def _on_discard_changed(self, event: GameEvent) -> None:
        """Rummy: a new discard top is a card that has left the stock and is now known."""
        card = event.payload.get("to")
        if card:
            self._record_known(str(card), self._public.to_move)

    def _record_known(self, card: Card, seat: int) -> None:
        """Remember a card that is visible on the table. Copies are limited by the deck."""
        code = card.strip().upper()
        seen = sum(1 for _, played in self._played if played == code)
        seen += self._board.my_hand.count(code)
        if seen >= self._ruleset.deck_copies:
            logger.debug("Ignoring extra sighting of %s", code)
            return
        self._played.append((seat, code))

    def _on_turn_changed(self, event: GameEvent) -> None:
        to_seat = event.payload.get("to_seat")
        if to_seat is not None and self._public.phase == Phase.PLAYING:
            self._public = replace(self._public, to_move=int(to_seat))

    def _reset_tracking(self) -> None:
        confirmed = self._reconciler.confirmed_state
        seat = self._my_seat
        if confirmed is not None and confirmed.active_seat is not None:
            seat = confirmed.active_seat
        self._played = []
        self._voids = {}
        self._public = fresh_public_state(self._ruleset, seat)

    def _sync_board(self, confirmed: ObservedState) -> None:
        self._board = BoardState(
            my_hand=list(confirmed.my_hand),
            table_cards=list(confirmed.table_cards),
            discard_top=confirmed.discard_top,
            active_seat=confirmed.active_seat,
            is_my_turn=confirmed.is_my_turn,
            unseen_count=None,
        )

    def _rummy_public(self) -> GameState:
        """Rummy state for the belief. The hidden stock and opponent hands are filled in
        by determinize()."""
        seats = self._ruleset.seat_count
        discard = (self._board.discard_top,) if self._board.discard_top else ()
        drawn = len(self._board.my_hand) > self._ruleset.hand_size
        return GameState(
            phase=Phase.PLAYING,
            to_move=self._my_seat,
            hands=((),) * seats,
            trick=(),
            trick_leader=self._my_seat,
            tricks_taken=(0,) * seats,
            bids=(None,) * seats,
            spades_broken=False,
            round_number=1,
            cumulative_scores=(0.0,) * seats,
            stock=(),
            discard_pile=discard,
            extra=((DRAWN_KEY, drawn), (PICKED_KEY, None)),
        )

    def _build_belief(self) -> BeliefState:
        if self._is_rummy:
            return BeliefState(
                self._ruleset,
                self._my_seat,
                self._board.my_hand,
                self._rummy_public(),
                self._played,
                hidden_stock=True,
            )

        public = replace(self._public, to_move=self._my_seat)
        belief = BeliefState(
            self._ruleset,
            self._my_seat,
            self._board.my_hand,
            public,
            self._played,
        )
        for seat, suits in self._voids.items():
            for suit in suits:
                belief.add_void(seat, suit)
        return belief

    def _local_hands(self) -> tuple[tuple[Card, ...], ...]:
        return tuple(
            tuple(self._board.my_hand) if seat == self._my_seat else ()
            for seat in range(self._ruleset.seat_count)
        )

    def _unseen_cards(self) -> list[str]:
        """Deck cards not in my hand or already played, with copy counts.

        Counted as a multiset, so two-deck games such as Rummy show each copy.
        """
        remaining = Counter(self._ruleset.deck())
        remaining.subtract(Counter(self._board.my_hand))
        remaining.subtract(Counter(card for _, card in self._played))
        cards: list[str] = []
        for card, count in remaining.items():
            if count > 0:
                cards.extend([card] * count)
        return sorted(cards)

    def _board_payload(self) -> dict[str, Any]:
        payload = self._board.to_payload()
        unseen = self._unseen_cards()
        payload["unseen_cards"] = unseen
        payload["unseen_count"] = len(unseen)
        return payload

    async def _refresh(self) -> None:
        self._version += 1
        self._cancel_decision()
        await self._manager.push_board_state(self._board_payload())
        if self._board.is_my_turn:
            self._decision_task = asyncio.create_task(
                self._decide(self._version), name="decision"
            )

    def _cancel_decision(self) -> None:
        task = self._decision_task
        if task is not None and not task.done():
            task.cancel()
        self._decision_task = None

    async def _decide(self, version: int) -> None:
        try:
            belief = self._build_belief()
            if self._is_rummy:
                local = replace(
                    belief.public_state,
                    hands=self._local_hands(),
                    stock=tuple(self._unseen_cards()),
                )
            else:
                local = replace(belief.public_state, hands=self._local_hands())
            legal = self._ruleset.legal_moves(local)
        except (ValueError, RuntimeError) as exc:
            await self._pause(str(exc))
            return

        if not legal:
            return

        try:
            result = await asyncio.to_thread(self._solver.solve, belief, random.Random())
        except (ValueError, RuntimeError) as exc:
            await self._pause(str(exc))
            return

        if version != self._version:
            return
        top3 = result.top_3
        if not top3:
            return
        await self._manager.push_solver_top(top3)

        context = AdvisorContext(
            game_name=self._ruleset.name,
            game_phase=self._public.phase.value,
            my_hand=tuple(self._board.my_hand),
            table=tuple(self._board.table_cards),
            discard_top=self._board.discard_top,
            legal_moves=tuple(legal),
            solver_top_3=tuple(top3),
        )
        advice = await self._brain.advise(context)
        if version != self._version:
            return
        await self._manager.push_claude_advice(advice.to_dict())

    async def _pause(self, reason: str) -> None:
        logger.warning("Advisor paused: %s", reason)
        await self._manager.push_status("paused", reason)


class DemoBoard:
    """Board holder for demo mode. Applies manual overrides and pushes sample states."""

    def __init__(self, manager: ConnectionManager) -> None:
        self._manager = manager
        self._board = BoardState()
        self._lock = asyncio.Lock()

    async def replace(self, board: BoardState) -> None:
        async with self._lock:
            self._board = board
            payload = demo_payload(self._board)
        await self._manager.push_board_state(payload)

    async def handle_client_message(self, message: dict[str, Any]) -> None:
        kind = message.get("type")

        if kind == CLIENT_MSG_SWITCH_GAME:
            await self._manager.push_status(
                "error",
                "Game switching works in live mode. Restart without --demo to use it.",
            )
            return

        if kind != CLIENT_MSG_MANUAL_OVERRIDE:
            return
        try:
            request = parse_override(message)
        except ValueError as exc:
            await self._manager.push_status("error", str(exc))
            return
        async with self._lock:
            apply_override(self._board, request)
            payload = demo_payload(self._board)
        await self._manager.push_board_state(payload)


DEMO_SCENARIOS: list[dict[str, Any]] = [
    {
        "board": {
            "my_hand": ["AS", "KH", "10D", "7C", "2S"],
            "table_cards": ["9S", "JS"],
            "discard_top": "4H",
            "active_seat": 0,
            "is_my_turn": True,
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


async def run_demo(
    manager: ConnectionManager,
    demo_board: DemoBoard,
    stop: asyncio.Event,
) -> None:
    await manager.broadcast(MSG_GAME, game_info(get_ruleset("callbreak")))
    await manager.push_status("demo", "Showing sample data; no phone is connected")
    index = 0
    while not stop.is_set():
        scenario = DEMO_SCENARIOS[index % len(DEMO_SCENARIOS)]
        index += 1

        await demo_board.replace(board_from_scenario(scenario["board"]))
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


class ClientRouter:
    """Forwards dashboard messages to whichever mode is active."""

    def __init__(self) -> None:
        self.handler: Optional[Any] = None

    async def __call__(self, message: dict[str, Any]) -> None:
        if self.handler is not None:
            await self.handler(message)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def create_app(demo: bool) -> FastAPI:
    if not INDEX_PATH.is_file():
        raise RuntimeError(f"Dashboard page not found at {INDEX_PATH}")

    router = ClientRouter()
    manager = ConnectionManager(on_client_message=router)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        stop = asyncio.Event()
        tasks: list[asyncio.Task[None]] = []
        reader: Optional[StreamReader] = None
        pipeline: Optional[LivePipeline] = None
        vision: Optional[ClaudeVision] = None
        brain: Optional[ClaudeBrain] = None

        if demo:
            logger.info("Starting in demo mode; no phone or stream is used")
            demo_board = DemoBoard(manager)
            router.handler = demo_board.handle_client_message
            tasks.append(
                asyncio.create_task(run_demo(manager, demo_board, stop), name="demo-loop")
            )
        else:
            ruleset = get_ruleset()
            my_seat = _env_int("MY_SEAT", DEFAULT_MY_SEAT)
            budget_ms = _env_float("SOLVER_BUDGET_MS", DEFAULT_BUDGET_MS)
            logger.info("Game: %s, local seat: %d", ruleset.name, my_seat)

            reader = StreamReader(StreamConfig.from_env())
            watchdog = AdbWatchdog(
                WatchdogConfig.from_env(),
                reader.last_frame_at,
                reader.restart,
            )
            detector = CardDetector.from_disk()
            reconciler = StateReconciler(
                max_copies=ruleset.deck_copies,
                max_hand_cards=ruleset.max_hand_size,
            )
            vision = ClaudeVision()
            brain = ClaudeBrain.from_env()
            solver = ISMCTSSolver(ruleset, budget_ms=budget_ms)

            pipeline = LivePipeline(
                manager=manager,
                reader=reader,
                ruleset=ruleset,
                detector=detector,
                reconciler=reconciler,
                vision=vision,
                brain=brain,
                solver=solver,
                my_seat=my_seat,
            )
            router.handler = pipeline.handle_client_message
            await pipeline.announce()

            try:
                await asyncio.to_thread(reader.start)
            except RuntimeError as exc:
                logger.error("Could not start scrcpy: %s", exc)
                await manager.push_status("error", str(exc))

            tasks.append(asyncio.create_task(watchdog.run(stop), name="adb-watchdog"))
            tasks.append(asyncio.create_task(monitor_stream(reader, manager, stop), name="stream-monitor"))
            tasks.append(asyncio.create_task(pipeline.run(stop), name="pipeline"))

        try:
            yield
        finally:
            stop.set()
            if tasks:
                _, pending = await asyncio.wait(tasks, timeout=SHUTDOWN_TIMEOUT_S)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            if pipeline is not None:
                await pipeline.shutdown()
            if reader is not None:
                await asyncio.to_thread(reader.stop)
            if brain is not None:
                await brain.close()
            if vision is not None:
                await vision.close()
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
