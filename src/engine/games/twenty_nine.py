"""29 (Twenty-Nine) rule set for four players in fixed partnerships.

Rules implemented:
- 32-card deck: 7, 8, Q, K, 10, A, 9, J in each suit. Eight cards per player.
- Teams are seats (0, 2) and (1, 3). Seat 0 leads the first trick.
- Trump: seat 0 declares the trump suit first, with the move "TRUMP:<S|H|D|C>".
  This replaces the full bidding round, so the rest of the round is played with a
  known trump suit.
- Card strength for every suit: J > 9 > A > 10 > K > Q > 8 > 7.
- Follow the led suit when possible. If void in the led suit, play a trump when
  possible. Otherwise play any card.
- Card points: J = 3, 9 = 2, A = 1, 10 = 1, and every other card 0. The team that
  wins the last trick gets 1 extra point. A full round totals 29 points.
- A round ends when all hands are empty. evaluate() returns the team's share of the
  points scored in the round.

Move encoding: "TRUMP:<suit>" for the trump declaration, and a card code such as "10H"
for play.

Extra game state, stored in GameState.extra:
- "trump": the declared trump suit, or None before declaration.
- "points": points won per seat, as a tuple of four ints.
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Optional

from src.engine.base_rules import (
    SUITS,
    Card,
    GameState,
    Move,
    Phase,
    RuleSet,
    TrickEntry,
    deal_hands,
    rank_of,
    suit_of,
)

TRUMP_PREFIX = "TRUMP:"
TRUMP_KEY = "trump"
POINTS_KEY = "points"
LAST_TRICK_BONUS = 1

STRENGTH_ORDER: tuple[str, ...] = ("7", "8", "Q", "K", "10", "A", "9", "J")
CARD_POINTS: dict[str, int] = {"J": 3, "9": 2, "A": 1, "10": 1}


def card_strength(card: Card) -> int:
    return STRENGTH_ORDER.index(rank_of(card))


def card_points(card: Card) -> int:
    return CARD_POINTS.get(rank_of(card), 0)


class TwentyNineRules(RuleSet):
    name = "29"
    seat_count = 4
    hand_size = 8
    max_hand_size = 8
    deck_copies = 1
    ranks = STRENGTH_ORDER
    uses_jokers = False
    joker_count = 0

    def deck(self) -> tuple[Card, ...]:
        return self.build_deck()

    def initial_state(self, rng: random.Random) -> GameState:
        hands = deal_hands(rng, self.deck(), self.seat_count, self.hand_size)
        return GameState(
            phase=Phase.BIDDING,
            to_move=0,
            hands=hands,
            trick=(),
            trick_leader=0,
            tricks_taken=(0,) * self.seat_count,
            bids=(None,) * self.seat_count,
            spades_broken=False,
            round_number=1,
            cumulative_scores=(0.0,) * self.seat_count,
            extra=((TRUMP_KEY, None), (POINTS_KEY, (0,) * self.seat_count)),
        )

    def team_of(self, seat: int) -> int:
        return seat % 2

    def legal_moves(self, state: GameState) -> tuple[Move, ...]:
        if state.phase == Phase.BIDDING:
            if state.get_extra(TRUMP_KEY) is not None:
                return ()
            return tuple(f"{TRUMP_PREFIX}{suit}" for suit in SUITS)
        if state.phase == Phase.PLAYING:
            return self._playable_cards(state)
        return ()

    def apply_move(self, state: GameState, move: Move) -> GameState:
        if state.phase == Phase.BIDDING:
            return self._apply_trump(state, move)
        if state.phase == Phase.PLAYING:
            return self._apply_card(state, move)
        raise ValueError(f"No moves are allowed in phase {state.phase.value}")

    def is_terminal(self, state: GameState) -> bool:
        return state.phase in (Phase.ROUND_OVER, Phase.GAME_OVER)

    def evaluate(self, state: GameState, seat: int) -> float:
        points = state.get_extra(POINTS_KEY, (0,) * self.seat_count)
        team = self.team_of(seat)
        mine = 0
        theirs = 0
        for index, value in enumerate(points):
            if self.team_of(index) == team:
                mine += value
            else:
                theirs += value
        total = mine + theirs
        if total == 0:
            return 0.5
        return mine / total

    def infer_voids(
        self,
        prev_state: GameState,
        move: Move,
        next_state: GameState,
    ) -> dict[int, frozenset[str]]:
        if prev_state.phase != Phase.PLAYING or not prev_state.trick:
            return {}
        trump = prev_state.get_extra(TRUMP_KEY)
        led = prev_state.led_suit()
        if trump is None or led is None:
            return {}

        seat = prev_state.to_move
        suit = suit_of(move)
        if suit == led:
            return {}

        voids = {led}
        if suit != trump:
            voids.add(trump)
        return {seat: frozenset(voids)}

    def _playable_cards(self, state: GameState) -> tuple[Card, ...]:
        seat = state.to_move
        hand = state.hands[seat]
        if not hand:
            return ()
        if not state.trick:
            return tuple(hand)

        led = state.led_suit()
        trump = state.get_extra(TRUMP_KEY)
        if led is None:
            return tuple(hand)

        follow = tuple(card for card in hand if suit_of(card) == led)
        if follow:
            return follow

        if trump is not None:
            trumps = tuple(card for card in hand if suit_of(card) == trump)
            if trumps:
                return trumps
        return tuple(hand)

    def _beats(self, card: Card, best: Card, trump: Optional[str]) -> bool:
        card_is_trump = trump is not None and suit_of(card) == trump
        best_is_trump = trump is not None and suit_of(best) == trump
        if card_is_trump != best_is_trump:
            return card_is_trump
        if suit_of(card) != suit_of(best):
            return False
        return card_strength(card) > card_strength(best)

    def _trick_winner(self, trick: tuple[TrickEntry, ...], trump: Optional[str]) -> int:
        best = trick[0]
        for entry in trick[1:]:
            if self._beats(entry.card, best.card, trump):
                best = entry
        return best.seat

    def _apply_trump(self, state: GameState, move: Move) -> GameState:
        if state.get_extra(TRUMP_KEY) is not None:
            raise ValueError("Trump has already been declared")
        if not move.startswith(TRUMP_PREFIX):
            raise ValueError(f"Invalid trump declaration: {move!r}")
        suit = move[len(TRUMP_PREFIX):].upper()
        if suit not in SUITS:
            raise ValueError(f"Invalid trump suit: {suit!r}")

        declared = state.with_extra(TRUMP_KEY, suit)
        return replace(declared, phase=Phase.PLAYING, to_move=0, trick_leader=0)

    def _apply_card(self, state: GameState, move: Move) -> GameState:
        seat = state.to_move
        card = move
        hand = list(state.hands[seat])
        if card not in hand:
            raise ValueError(f"Seat {seat} does not hold {card}")
        hand.remove(card)
        hands = _replace_hand(state.hands, seat, tuple(hand))

        trick = state.trick + (TrickEntry(seat=seat, card=card),)
        if len(trick) < self.seat_count:
            return replace(
                state,
                hands=hands,
                trick=trick,
                to_move=(seat + 1) % self.seat_count,
            )

        trump = state.get_extra(TRUMP_KEY)
        winner = self._trick_winner(trick, trump)
        trick_points = sum(card_points(entry.card) for entry in trick)

        is_last_trick = all(len(hand_cards) == 0 for hand_cards in hands)
        if is_last_trick:
            trick_points += LAST_TRICK_BONUS

        points = list(state.get_extra(POINTS_KEY, (0,) * self.seat_count))
        points[winner] += trick_points
        taken = list(state.tricks_taken)
        taken[winner] += 1

        next_state = replace(
            state,
            hands=hands,
            trick=(),
            trick_leader=winner,
            to_move=winner,
            tricks_taken=tuple(taken),
        ).with_extra(POINTS_KEY, tuple(points))

        if is_last_trick:
            return replace(next_state, phase=Phase.ROUND_OVER)
        return next_state


def _replace_hand(
    hands: tuple[tuple[Card, ...], ...],
    seat: int,
    hand: tuple[Card, ...],
) -> tuple[tuple[Card, ...], ...]:
    return tuple(hand if index == seat else current for index, current in enumerate(hands))


__all__ = ["TwentyNineRules", "card_strength", "card_points"]
