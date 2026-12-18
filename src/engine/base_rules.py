"""Abstract rule set interface shared by every supported card game.

Each game implements a RuleSet. The engine (belief tracker, solver, reconciler
integration) talks only to this interface, so adding a game means adding one file.

Conventions:
- A card is a string code: rank then suit letter, for example "AS", "10H", "7D".
- A printed joker is the code "PJ". It exists only in games with uses_jokers=True.
- A move is a string. For playing a card it is the card code. For bidding it is
  "BID:<n>" (Callbreak). For Rummy it may be "DRAW_DECK", "DRAW_DISCARD",
  "DISCARD:<card>" or "DECLARE:<card>". Each game documents its own move encodings.
- States are immutable. apply_move returns a new state and never mutates its input.
- evaluate returns a value in [0.0, 1.0] for the given seat's team, where 1.0 is a
  win and 0.0 is a loss.
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Sequence

Card = str
Move = str

SUITS: tuple[str, ...] = ("S", "H", "D", "C")
RANK_VALUES: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}
RANKS: tuple[str, ...] = tuple(RANK_VALUES)

JOKER_CODE = "PJ"
JOKER_SUIT = "P"
JOKER_RANK = "PJ"
JOKER_VALUE = 0


class Phase(str, Enum):
    BIDDING = "bidding"
    PLAYING = "playing"
    ROUND_OVER = "round_over"
    GAME_OVER = "game_over"


@dataclass(frozen=True)
class TrickEntry:
    seat: int
    card: Card


@dataclass(frozen=True)
class GameState:
    """Immutable snapshot of a game. Hands are visible here, so this is the
    full (omniscient) state. The belief tracker is responsible for hiding it.

    stock and discard_pile are used by draw-and-discard games such as Rummy.
    extra holds game-specific data as (key, value) pairs; read it with get_extra().
    """

    phase: Phase
    to_move: int
    hands: tuple[tuple[Card, ...], ...]
    trick: tuple[TrickEntry, ...] = ()
    trick_leader: int = 0
    tricks_taken: tuple[int, ...] = (0, 0, 0, 0)
    bids: tuple[Optional[int], ...] = (None, None, None, None)
    spades_broken: bool = False
    round_number: int = 1
    cumulative_scores: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    stock: tuple[Card, ...] = ()
    discard_pile: tuple[Card, ...] = ()
    extra: tuple[tuple[str, Any], ...] = ()

    def hand_of(self, seat: int) -> tuple[Card, ...]:
        return self.hands[seat]

    def led_suit(self) -> Optional[str]:
        return suit_of(self.trick[0].card) if self.trick else None

    def cards_remaining(self) -> int:
        return sum(len(hand) for hand in self.hands)

    def get_extra(self, key: str, default: Any = None) -> Any:
        for name, value in self.extra:
            if name == key:
                return value
        return default

    def with_extra(self, key: str, value: Any) -> "GameState":
        """Return a copy with extra[key] set to value. Does not mutate self."""
        from dataclasses import replace

        kept = tuple((name, current) for name, current in self.extra if name != key)
        return replace(self, extra=kept + ((key, value),))


def is_joker(card: Card) -> bool:
    return card.strip().upper() == JOKER_CODE


def suit_of(card: Card) -> str:
    code = card.strip().upper()
    if code == JOKER_CODE:
        return JOKER_SUIT
    suit = code[-1:]
    if suit not in SUITS:
        raise ValueError(f"Invalid card suit in '{card}'")
    return suit


def rank_of(card: Card) -> str:
    code = card.strip().upper()
    if code == JOKER_CODE:
        return JOKER_RANK
    rank = code[:-1]
    if rank not in RANK_VALUES:
        raise ValueError(f"Invalid card rank in '{card}'")
    return rank


def rank_value(card: Card) -> int:
    code = card.strip().upper()
    if code == JOKER_CODE:
        return JOKER_VALUE
    return RANK_VALUES[rank_of(code)]


def validate_card(card: Card, uses_jokers: bool = False) -> Card:
    """Return the normalized card code, or raise ValueError if it is not a valid card."""
    code = card.strip().upper()
    if code == JOKER_CODE:
        if not uses_jokers:
            raise ValueError("Printed jokers are not used in this game")
        return code
    if len(code) < 2:
        raise ValueError(f"Invalid card code: {card!r}")
    rank = code[:-1]
    suit = code[-1]
    if rank not in RANK_VALUES or suit not in SUITS:
        raise ValueError(f"Invalid card code: {card!r}")
    return code


def card_regex(uses_jokers: bool = False) -> re.Pattern[str]:
    """Pattern that matches a card code. Includes PJ only when uses_jokers is True."""
    base = r"(10|[2-9JQKA])[SHDC]"
    if uses_jokers:
        return re.compile(rf"^(?:{base}|{JOKER_CODE})$")
    return re.compile(rf"^{base}$")


def standard_deck(
    ranks: Sequence[str] = RANKS,
    copies: int = 1,
    include_jokers: int = 0,
) -> tuple[Card, ...]:
    """Build a deck from the given ranks, repeated `copies` times, plus printed jokers."""
    if copies < 1:
        raise ValueError("copies must be at least 1")
    if include_jokers < 0:
        raise ValueError("include_jokers must not be negative")
    cards: list[Card] = [
        f"{rank}{suit}" for _ in range(copies) for suit in SUITS for rank in ranks
    ]
    cards.extend([JOKER_CODE] * include_jokers)
    return tuple(cards)


def deal_hands(
    rng: random.Random,
    deck: Sequence[Card],
    seat_count: int,
    hand_size: int,
) -> tuple[tuple[Card, ...], ...]:
    if seat_count * hand_size > len(deck):
        raise ValueError("Deck is too small for the requested deal")
    shuffled = list(deck)
    rng.shuffle(shuffled)
    return tuple(
        tuple(sorted(shuffled[seat * hand_size : (seat + 1) * hand_size], key=_sort_key))
        for seat in range(seat_count)
    )


def _sort_key(card: Card) -> tuple[str, int]:
    return suit_of(card), rank_value(card)


class RuleSet(ABC):
    """Interface every card game implements."""

    name: str = ""
    seat_count: int = 4
    hand_size: int = 13
    max_hand_size: int = 13
    deck_copies: int = 1
    ranks: tuple[str, ...] = RANKS
    uses_jokers: bool = False
    joker_count: int = 0

    @abstractmethod
    def deck(self) -> tuple[Card, ...]:
        """Every card in the game, as codes."""

    @abstractmethod
    def initial_state(self, rng: random.Random) -> GameState:
        """Shuffle, deal, and return the starting state."""

    @abstractmethod
    def legal_moves(self, state: GameState) -> tuple[Move, ...]:
        """Every legal move for state.to_move. Empty if the state is terminal."""

    @abstractmethod
    def apply_move(self, state: GameState, move: Move) -> GameState:
        """Return the state after move. Must not mutate state. Assumes move is legal."""

    @abstractmethod
    def is_terminal(self, state: GameState) -> bool:
        """True when the game has ended."""

    @abstractmethod
    def evaluate(self, state: GameState, seat: int) -> float:
        """Return the value in [0.0, 1.0] for seat's team. Intended for terminal states."""

    @abstractmethod
    def infer_voids(
        self,
        prev_state: GameState,
        move: Move,
        next_state: GameState,
    ) -> dict[int, frozenset[str]]:
        """Return suits each seat is proven void in, from the move just played.

        Only facts that follow from this single move are returned. The belief
        tracker accumulates them across the whole game.
        """

    def build_deck(self) -> tuple[Card, ...]:
        """Standard deck for this game's settings: ranks, copies, and jokers."""
        jokers = self.joker_count if self.uses_jokers else 0
        return standard_deck(ranks=self.ranks, copies=self.deck_copies, include_jokers=jokers)

    def validate_card(self, card: Card) -> Card:
        """Normalize a card code and check it belongs to this game."""
        code = validate_card(card, self.uses_jokers)
        if code != JOKER_CODE and rank_of(code) not in self.ranks:
            raise ValueError(f"{code} is not used in {self.name}")
        return code

    def team_of(self, seat: int) -> int:
        """Team index for a seat. Individual games use the seat itself."""
        return seat

    def require_legal(self, state: GameState, move: Move) -> None:
        if move not in self.legal_moves(state):
            raise ValueError(
                f"Illegal move {move!r} for seat {state.to_move} in phase {state.phase.value}"
            )

    def trick_winner(
        self,
        trick: Sequence[TrickEntry],
        trump_suit: Optional[str],
    ) -> int:
        """Seat that wins a complete trick. Highest trump wins; otherwise the
        highest card of the led suit wins."""
        if not trick:
            raise ValueError("Cannot determine the winner of an empty trick")

        led = suit_of(trick[0].card)
        best = trick[0]
        best_is_trump = trump_suit is not None and suit_of(best.card) == trump_suit
        best_value = rank_value(best.card)

        for entry in trick[1:]:
            is_trump = trump_suit is not None and suit_of(entry.card) == trump_suit
            value = rank_value(entry.card)
            if is_trump and not best_is_trump:
                best, best_is_trump, best_value = entry, True, value
            elif is_trump == best_is_trump:
                if is_trump:
                    if value > best_value:
                        best, best_value = entry, value
                elif suit_of(entry.card) == led and value > best_value:
                    best, best_value = entry, value

        return best.seat


__all__ = [
    "Card",
    "Move",
    "SUITS",
    "RANK_VALUES",
    "RANKS",
    "JOKER_CODE",
    "JOKER_SUIT",
    "JOKER_RANK",
    "Phase",
    "TrickEntry",
    "GameState",
    "RuleSet",
    "is_joker",
    "suit_of",
    "rank_of",
    "rank_value",
    "validate_card",
    "card_regex",
    "standard_deck",
    "deal_hands",
]
