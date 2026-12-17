"""Callbreak rule set for four players.

Rules implemented:
- 52-card deck, 13 cards per player. Spades is always trump.
- Bidding: each seat bids once, from seat 0 in order, with a bid of "BID:1" to "BID:8".
  Play starts once all four seats have bid, led by seat 0.
- Follow suit when possible.
- If void in the led suit, play a trump when possible.
- If a card that beats the current trick winner is available, it must be played.
- A round ends after all 13 tricks. Scoring per seat: taking at least the bid scores the
  bid plus 0.1 per overtrick; falling short scores minus the bid.

Move encoding: "BID:<n>" during bidding, and a card code such as "10H" during play.
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Optional

from src.engine.base_rules import (
    Card,
    GameState,
    Move,
    Phase,
    RuleSet,
    TrickEntry,
    deal_hands,
    rank_value,
    standard_deck,
    suit_of,
)


class CallbreakRules(RuleSet):
    name = "callbreak"
    seat_count = 4
    hand_size = 13

    TRUMP = "S"
    BID_MIN = 1
    BID_MAX = 8
    BID_PREFIX = "BID:"
    OVERTRICK_VALUE = 0.1

    def deck(self) -> tuple[Card, ...]:
        return standard_deck()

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
        )

    def legal_moves(self, state: GameState) -> tuple[Move, ...]:
        if state.phase == Phase.BIDDING:
            if state.bids[state.to_move] is not None:
                return ()
            return tuple(
                f"{self.BID_PREFIX}{n}" for n in range(self.BID_MIN, self.BID_MAX + 1)
            )
        if state.phase == Phase.PLAYING:
            return self._playable_cards(state)
        return ()

    def apply_move(self, state: GameState, move: Move) -> GameState:
        if state.phase == Phase.BIDDING:
            return self._apply_bid(state, move)
        if state.phase == Phase.PLAYING:
            return self._apply_card(state, move)
        raise ValueError(f"No moves are allowed in phase {state.phase.value}")

    def is_terminal(self, state: GameState) -> bool:
        return state.phase in (Phase.ROUND_OVER, Phase.GAME_OVER)

    def evaluate(self, state: GameState, seat: int) -> float:
        scores = state.cumulative_scores
        low = min(scores)
        high = max(scores)
        if high - low < 1e-9:
            return 0.5
        return (scores[seat] - low) / (high - low)

    def infer_voids(
        self,
        prev_state: GameState,
        move: Move,
        next_state: GameState,
    ) -> dict[int, frozenset[str]]:
        if prev_state.phase != Phase.PLAYING or not prev_state.trick:
            return {}

        seat = prev_state.to_move
        led = prev_state.led_suit()
        if led is None:
            return {}

        suit = suit_of(move)
        voids: set[str] = set()
        if suit != led:
            voids.add(led)
            if suit != self.TRUMP:
                voids.add(self.TRUMP)

        if not voids:
            return {}
        return {seat: frozenset(voids)}

    def _playable_cards(self, state: GameState) -> tuple[Card, ...]:
        seat = state.to_move
        hand = state.hands[seat]
        if not hand:
            return ()
        if not state.trick:
            return tuple(hand)

        led = state.led_suit()
        if led is None:
            return tuple(hand)

        follow = tuple(card for card in hand if suit_of(card) == led)
        if follow:
            candidates = follow
        else:
            trumps = tuple(card for card in hand if suit_of(card) == self.TRUMP)
            candidates = trumps if trumps else tuple(hand)

        best = self._current_best_card(state.trick)
        beaters = tuple(card for card in candidates if self._beats(card, best))
        return beaters if beaters else candidates

    def _current_best_card(self, trick: tuple[TrickEntry, ...]) -> Card:
        winner_seat = self.trick_winner(trick, self.TRUMP)
        return next(entry.card for entry in trick if entry.seat == winner_seat)

    def _beats(self, card: Card, best: Card) -> bool:
        card_is_trump = suit_of(card) == self.TRUMP
        best_is_trump = suit_of(best) == self.TRUMP

        if card_is_trump and not best_is_trump:
            return True
        if card_is_trump != best_is_trump:
            return False
        if card_is_trump:
            return rank_value(card) > rank_value(best)
        if suit_of(card) == suit_of(best):
            return rank_value(card) > rank_value(best)
        return False

    def _apply_bid(self, state: GameState, move: Move) -> GameState:
        seat = state.to_move
        if state.bids[seat] is not None:
            raise ValueError(f"Seat {seat} has already bid")
        bid = self._parse_bid(move)

        bids = list(state.bids)
        bids[seat] = bid
        bids_tuple = tuple(bids)

        if all(value is not None for value in bids_tuple):
            return replace(
                state,
                bids=bids_tuple,
                phase=Phase.PLAYING,
                to_move=state.trick_leader,
            )
        return replace(state, bids=bids_tuple, to_move=(seat + 1) % self.seat_count)

    def _parse_bid(self, move: Move) -> int:
        if not move.startswith(self.BID_PREFIX):
            raise ValueError(f"Invalid bid move: {move!r}")
        try:
            value = int(move[len(self.BID_PREFIX):])
        except ValueError as exc:
            raise ValueError(f"Invalid bid move: {move!r}") from exc
        if not self.BID_MIN <= value <= self.BID_MAX:
            raise ValueError(f"Bid {value} is outside {self.BID_MIN} to {self.BID_MAX}")
        return value

    def _apply_card(self, state: GameState, move: Move) -> GameState:
        seat = state.to_move
        card = move
        hand = list(state.hands[seat])
        if card not in hand:
            raise ValueError(f"Seat {seat} does not hold {card}")
        hand.remove(card)
        hands = _replace_hand(state.hands, seat, tuple(hand))

        spades_broken = state.spades_broken or suit_of(card) == self.TRUMP
        trick = state.trick + (TrickEntry(seat=seat, card=card),)

        if len(trick) < self.seat_count:
            return replace(
                state,
                hands=hands,
                trick=trick,
                to_move=(seat + 1) % self.seat_count,
                spades_broken=spades_broken,
            )

        winner = self.trick_winner(trick, self.TRUMP)
        taken = list(state.tricks_taken)
        taken[winner] += 1
        next_state = replace(
            state,
            hands=hands,
            trick=(),
            trick_leader=winner,
            to_move=winner,
            tricks_taken=tuple(taken),
            spades_broken=spades_broken,
        )

        if all(len(hand_cards) == 0 for hand_cards in hands):
            round_scores = self._round_scores(next_state.bids, next_state.tricks_taken)
            cumulative = tuple(
                total + delta
                for total, delta in zip(state.cumulative_scores, round_scores)
            )
            return replace(
                next_state,
                phase=Phase.ROUND_OVER,
                cumulative_scores=cumulative,
            )
        return next_state

    def _round_scores(
        self,
        bids: tuple[Optional[int], ...],
        tricks: tuple[int, ...],
    ) -> tuple[float, ...]:
        scores: list[float] = []
        for bid, taken in zip(bids, tricks):
            required = bid if bid is not None else 0
            if taken >= required:
                scores.append(required + self.OVERTRICK_VALUE * (taken - required))
            else:
                scores.append(-float(required))
        return tuple(scores)


def _replace_hand(
    hands: tuple[tuple[Card, ...], ...],
    seat: int,
    hand: tuple[Card, ...],
) -> tuple[tuple[Card, ...], ...]:
    return tuple(hand if index == seat else current for index, current in enumerate(hands))


__all__ = ["CallbreakRules"]
