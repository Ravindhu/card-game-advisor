"""State reconciler.

Turns a stream of noisy ObservedState frames from the detector into stable,
discrete game events:
- Debounce: a new state is accepted only after REQUIRED_CONSECUTIVE_FRAMES
  identical readings arrive close together, so animations are ignored.
- Hash gate: states whose canonical SHA-256 digest matches the confirmed state
  are discarded immediately.
- Hard snap: a confirmed state that breaks game invariants (for example, a card
  appearing in two zones) replaces the confirmed state without emitting events.
- Low confidence: readings below MIN_CONFIDENCE never confirm a state; a
  LOW_CONFIDENCE event fires once a low-confidence stretch lasts long enough to
  justify the vision fallback.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from src.vision.detector import ObservedState

logger = logging.getLogger(__name__)

REQUIRED_CONSECUTIVE_FRAMES = 2
MAX_FRAME_GAP_MS = 500
MIN_CONFIDENCE = 0.80
LOW_CONFIDENCE_HOLD_MS = 1500
MAX_HAND_CARDS = 13
MAX_TABLE_CARDS = 8


class EventType(str, Enum):
    STATE_INITIALIZED = "STATE_INITIALIZED"
    CARD_PLAYED = "CARD_PLAYED"
    HAND_UPDATED = "HAND_UPDATED"
    DISCARD_CHANGED = "DISCARD_CHANGED"
    TURN_CHANGED = "TURN_CHANGED"
    STATE_SNAPPED = "STATE_SNAPPED"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"


@dataclass(frozen=True)
class GameEvent:
    type: EventType
    timestamp_ms: int
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "timestamp_ms": self.timestamp_ms,
            "payload": dict(self.payload),
        }


def canonical_json(state: ObservedState) -> str:
    """Stable JSON of the game-relevant fields.

    Timestamp and confidence are excluded so that identical board contents
    produce identical digests across frames.
    """
    semantic = {
        "is_my_turn": state.is_my_turn,
        "my_hand": list(state.my_hand),
        "table_cards": list(state.table_cards),
        "discard_top": state.discard_top,
        "active_seat": state.active_seat,
    }
    return json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def state_digest(state: ObservedState) -> str:
    return hashlib.sha256(canonical_json(state).encode("utf-8")).hexdigest()


def find_invariant_violation(state: ObservedState) -> Optional[str]:
    """Return a description of the first broken game invariant, or None."""
    cards = list(state.my_hand) + list(state.table_cards)
    if state.discard_top is not None:
        cards.append(state.discard_top)

    seen: set[str] = set()
    for card in cards:
        if card in seen:
            return f"duplicate card {card} across zones"
        seen.add(card)

    if len(state.my_hand) > MAX_HAND_CARDS:
        return f"hand has {len(state.my_hand)} cards (max {MAX_HAND_CARDS})"
    if len(state.table_cards) > MAX_TABLE_CARDS:
        return f"table has {len(state.table_cards)} cards (max {MAX_TABLE_CARDS})"
    return None


class StateReconciler:
    """Accepts ObservedState frames and emits GameEvents for confirmed changes."""

    def __init__(
        self,
        required_consecutive: int = REQUIRED_CONSECUTIVE_FRAMES,
        max_frame_gap_ms: int = MAX_FRAME_GAP_MS,
        min_confidence: float = MIN_CONFIDENCE,
        low_confidence_hold_ms: int = LOW_CONFIDENCE_HOLD_MS,
    ) -> None:
        if required_consecutive < 1:
            raise ValueError("required_consecutive must be at least 1")
        self._required = required_consecutive
        self._max_gap_ms = max_frame_gap_ms
        self._min_confidence = min_confidence
        self._low_hold_ms = low_confidence_hold_ms

        self._confirmed: Optional[ObservedState] = None
        self._confirmed_digest: Optional[str] = None

        self._candidate_digest: Optional[str] = None
        self._candidate_count = 0
        self._candidate_ts = 0
        self._candidate_state: Optional[ObservedState] = None

        self._low_since_ms: Optional[int] = None
        self._low_reported = False

    @property
    def confirmed_state(self) -> Optional[ObservedState]:
        return self._confirmed

    def reset(self) -> None:
        """Forget everything. Call after a stream restart or a manual reset."""
        self._confirmed = None
        self._confirmed_digest = None
        self._clear_candidate()
        self._low_since_ms = None
        self._low_reported = False

    def process(self, state: ObservedState) -> list[GameEvent]:
        events: list[GameEvent] = []
        events.extend(self._track_low_confidence(state))

        if state.confidence < self._min_confidence:
            self._clear_candidate()
            return events

        digest = state_digest(state)

        if self._confirmed_digest is not None and digest == self._confirmed_digest:
            self._clear_candidate()
            return events

        if (
            self._candidate_digest == digest
            and state.timestamp_ms - self._candidate_ts <= self._max_gap_ms
        ):
            self._candidate_count += 1
        else:
            self._candidate_digest = digest
            self._candidate_count = 1

        self._candidate_ts = state.timestamp_ms
        self._candidate_state = state

        if self._candidate_count < self._required:
            logger.debug(
                "Candidate state %s... seen %d/%d frames",
                digest[:8],
                self._candidate_count,
                self._required,
            )
            return events

        confirmed_state = self._candidate_state
        self._clear_candidate()
        if confirmed_state is None:
            return events

        events.extend(self._commit(confirmed_state, digest))
        return events

    def _clear_candidate(self) -> None:
        self._candidate_digest = None
        self._candidate_count = 0
        self._candidate_ts = 0
        self._candidate_state = None

    def _track_low_confidence(self, state: ObservedState) -> list[GameEvent]:
        if state.confidence >= self._min_confidence:
            self._low_since_ms = None
            self._low_reported = False
            return []

        if self._low_since_ms is None:
            self._low_since_ms = state.timestamp_ms
            return []

        duration_ms = state.timestamp_ms - self._low_since_ms
        if self._low_reported or duration_ms < self._low_hold_ms:
            return []

        self._low_reported = True
        return [
            GameEvent(
                type=EventType.LOW_CONFIDENCE,
                timestamp_ms=state.timestamp_ms,
                payload={
                    "confidence": round(state.confidence, 3),
                    "duration_ms": duration_ms,
                    "threshold": self._min_confidence,
                },
            )
        ]

    def _commit(self, state: ObservedState, digest: str) -> list[GameEvent]:
        previous = self._confirmed

        if previous is None:
            self._set_confirmed(state, digest)
            return [
                GameEvent(
                    type=EventType.STATE_INITIALIZED,
                    timestamp_ms=state.timestamp_ms,
                    payload=state.to_dict(),
                )
            ]

        violation = find_invariant_violation(state)
        if violation is not None:
            logger.warning("Hard state snap: %s", violation)
            self._set_confirmed(state, digest)
            return [
                GameEvent(
                    type=EventType.STATE_SNAPPED,
                    timestamp_ms=state.timestamp_ms,
                    payload={"reason": violation, "state": state.to_dict()},
                )
            ]

        events = diff_events(previous, state)
        self._set_confirmed(state, digest)
        return events

    def _set_confirmed(self, state: ObservedState, digest: str) -> None:
        self._confirmed = state
        self._confirmed_digest = digest


def diff_events(previous: ObservedState, current: ObservedState) -> list[GameEvent]:
    """Compare two confirmed states and emit the discrete events between them."""
    ts = current.timestamp_ms
    events: list[GameEvent] = []

    new_table_cards = [c for c in current.table_cards if c not in previous.table_cards]
    for card in new_table_cards:
        events.append(
            GameEvent(
                type=EventType.CARD_PLAYED,
                timestamp_ms=ts,
                payload={"card": card, "seat": previous.active_seat},
            )
        )

    if previous.discard_top != current.discard_top:
        events.append(
            GameEvent(
                type=EventType.DISCARD_CHANGED,
                timestamp_ms=ts,
                payload={"from": previous.discard_top, "to": current.discard_top},
            )
        )

    if sorted(previous.my_hand) != sorted(current.my_hand):
        added = [c for c in current.my_hand if c not in previous.my_hand]
        removed = [c for c in previous.my_hand if c not in current.my_hand]
        events.append(
            GameEvent(
                type=EventType.HAND_UPDATED,
                timestamp_ms=ts,
                payload={
                    "added": added,
                    "removed": removed,
                    "hand": list(current.my_hand),
                },
            )
        )

    if (previous.active_seat, previous.is_my_turn) != (current.active_seat, current.is_my_turn):
        events.append(
            GameEvent(
                type=EventType.TURN_CHANGED,
                timestamp_ms=ts,
                payload={
                    "from_seat": previous.active_seat,
                    "to_seat": current.active_seat,
                    "is_my_turn": current.is_my_turn,
                },
            )
        )

    return events


__all__ = [
    "EventType",
    "GameEvent",
    "StateReconciler",
    "canonical_json",
    "state_digest",
    "find_invariant_violation",
    "diff_events",
]
