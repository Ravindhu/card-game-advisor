"""Game-agnostic belief tracker.

Tracks what the local player knows about the hidden game state:
- my own hand and the cards already played (known cards)
- the unseen card pool, which is the deck minus known cards
- each seat's hand size, which is hand_size minus the seat's plays so far
- suit voids each seat has revealed, from RuleSet.infer_voids()

determinize() deals hidden opponent hands that match the unseen pool, the hand sizes
and every known void, and returns a full GameState for simulation.

The tracker never sees opponent hands. Public fields such as the trick, bids and
scores come from the GameState passed to observe(). Hands in that state are ignored.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import replace
from typing import Optional

from src.engine.base_rules import (
    Card,
    GameState,
    Move,
    Phase,
    RuleSet,
    standard_deck,
    suit_of,
)

DETERMINIZE_ATTEMPTS = 200


class BeliefState:
    """Belief about the hidden parts of one game, from one seat's point of view."""

    def __init__(
        self,
        ruleset: RuleSet,
        my_seat: int,
        my_hand: Iterable[Card],
        public_state: GameState,
        played: Iterable[tuple[int, Card]] = (),
    ) -> None:
        if not 0 <= my_seat < ruleset.seat_count:
            raise ValueError(f"my_seat {my_seat} is outside 0..{ruleset.seat_count - 1}")

        self._ruleset = ruleset
        self._my_seat = my_seat
        self._deck = frozenset(ruleset.deck())
        self._played: list[tuple[int, Card]] = []
        self._played_cards: set[Card] = set()
        self._played_by_seat: list[int] = [0] * ruleset.seat_count
        self._voids: dict[int, set[str]] = {seat: set() for seat in range(ruleset.seat_count)}
        self._my_hand: list[Card] = []
        self._public = public_state

        for seat, card in played:
            self._record_card(seat, card)

        self.set_my_hand(my_hand)

    @property
    def ruleset(self) -> RuleSet:
        return self._ruleset

    @property
    def my_seat(self) -> int:
        return self._my_seat

    @property
    def my_hand(self) -> tuple[Card, ...]:
        return tuple(self._my_hand)

    @property
    def public_state(self) -> GameState:
        return self._public

    def set_my_hand(self, cards: Iterable[Card]) -> None:
        """Replace the known hand, for example after reading it from the screen."""
        new_hand = list(cards)
        if len(set(new_hand)) != len(new_hand):
            raise ValueError("my_hand contains duplicate cards")
        for card in new_hand:
            if card not in self._deck:
                raise ValueError(f"{card} is not a card in {self._ruleset.name}")
            if card in self._played_cards:
                raise ValueError(f"{card} has already been played")

        expected = self._ruleset.hand_size - self._played_by_seat[self._my_seat]
        if len(new_hand) > expected:
            raise ValueError(
                f"my hand has {len(new_hand)} cards but at most {expected} are possible"
            )
        self._my_hand = new_hand

    def observe(self, prev_state: GameState, move: Move, next_state: GameState) -> None:
        """Record one move and the public state after it."""
        if prev_state.phase == Phase.PLAYING:
            seat = prev_state.to_move
            card = move
            if seat == self._my_seat:
                if card not in self._my_hand:
                    raise ValueError(f"Played {card} is not in my known hand")
                self._my_hand.remove(card)
            self._record_card(seat, card)

            inferred = self._ruleset.infer_voids(prev_state, move, next_state)
            for void_seat, suits in inferred.items():
                self._voids[void_seat].update(suits)

        self._public = next_state

    def add_void(self, seat: int, suit: str) -> None:
        """Record a void that was observed outside of a move."""
        if suit not in self._known_suits():
            raise ValueError(f"Unknown suit '{suit}'")
        self._voids[seat].add(suit)

    def known_cards(self) -> frozenset[Card]:
        return frozenset(self._my_hand) | frozenset(self._played_cards)

    def unseen_cards(self) -> frozenset[Card]:
        return self._deck - self.known_cards()

    def hand_size(self, seat: int) -> int:
        if seat == self._my_seat:
            return len(self._my_hand)
        return self._ruleset.hand_size - self._played_by_seat[seat]

    def voids_of(self, seat: int) -> frozenset[str]:
        return frozenset(self._voids[seat])

    def played_cards(self) -> tuple[tuple[int, Card], ...]:
        return tuple(self._played)

    def determinize(
        self,
        rng: random.Random,
        attempts: int = DETERMINIZE_ATTEMPTS,
    ) -> GameState:
        """Sample one full hidden deal that agrees with everything observed so far."""
        opponents = [seat for seat in range(self._ruleset.seat_count) if seat != self._my_seat]
        unseen = self.unseen_cards()
        required = {seat: self.hand_size(seat) for seat in opponents}

        if sum(required.values()) != len(unseen):
            raise RuntimeError(
                f"Inconsistent belief: {len(unseen)} unseen cards but "
                f"{sum(required.values())} opponent cards are expected"
            )

        order = sorted(opponents, key=lambda seat: -len(self._voids[seat]))

        for _ in range(attempts):
            remaining = set(unseen)
            assigned: dict[int, tuple[Card, ...]] = {}
            feasible = True

            for seat in order:
                candidates = sorted(
                    card
                    for card in remaining
                    if suit_of(card) not in self._voids[seat]
                )
                count = required[seat]
                if len(candidates) < count:
                    feasible = False
                    break
                chosen = rng.sample(candidates, count)
                assigned[seat] = tuple(chosen)
                remaining.difference_update(chosen)

            if feasible and not remaining:
                return self._build_state(assigned)

        raise RuntimeError("Could not determinize hands consistent with the known voids")

    def _build_state(self, assigned: dict[int, tuple[Card, ...]]) -> GameState:
        hands: list[tuple[Card, ...]] = []
        for seat in range(self._ruleset.seat_count):
            if seat == self._my_seat:
                hands.append(tuple(self._my_hand))
            else:
                hands.append(assigned[seat])
        return replace(self._public, hands=tuple(hands))

    def _record_card(self, seat: int, card: Card) -> None:
        if card not in self._deck:
            raise ValueError(f"{card} is not a card in {self._ruleset.name}")
        if card in self._played_cards:
            raise ValueError(f"{card} was already played")
        if card in self._my_hand:
            raise ValueError(f"{card} is in my known hand and cannot be played by seat {seat}")
        self._played.append((seat, card))
        self._played_cards.add(card)
        self._played_by_seat[seat] += 1

    def _known_suits(self) -> frozenset[str]:
        return frozenset(suit_of(card) for card in standard_deck())


__all__ = ["BeliefState", "DETERMINIZE_ATTEMPTS"]
