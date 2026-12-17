"""Abstract rule set interface shared by every supported card game.

Each game implements a RuleSet. The engine (belief tracker, solver, reconciler
integration) talks only to this interface, so adding a game means adding one file.

Conventions:
- A card is a string code: rank then suit letter, for example "AS", "10H", "7D".
- A move is a string. For playing a card it is the card code. For bidding it is
  "BID:<n>" (Callbreak). Each game documents its own move encodings.
- States are immutable. apply_move returns a new state and never mutates its input.
- evaluate returns a value in [0.0, 1.0] for the given seat's team, where 1.0 is a
  win and 0.0 is a loss.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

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
    full (omniscient) state. The belief tracker is responsible for hiding it."""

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

    def hand_of(self, seat: int) -> tuple[Card, ...]:
        return self.hands[seat]

    def led_suit(self) -> Optional[str]:
        return suit_of(self.trick[0].card) if self.trick else None

    def cards_remaining(self) -> int:
        return sum(len(hand) for hand in self.hands)


def suit_of(card: Card) -> str:
    suit = card[-1].upper()
    if suit not in SUITS:
        raise ValueError(f"Invalid card suit in '{card}'")
    return suit


def rank_of(card: Card) -> str:
    rank = card[:-1].upper()
    if rank not in RANK_VALUES:
        raise ValueError(f"Invalid card rank in '{card}'")
    return rank


def rank_value(card: Card) -> int:
    return RANK_VALUES[rank_of(card)]


def standard_deck() -> tuple[Card, ...]:
    return tuple(f"{rank}{suit}" for suit in SUITS for rank in RANKS)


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
    "Phase",
    "TrickEntry",
    "GameState",
    "RuleSet",
    "suit_of",
    "rank_of",
    "rank_value",
    "standard_deck",
    "deal_hands",
]
