"""Partnership Spades rule set for four players.

Rules implemented:
- 52-card deck, 13 cards per player. Spades is always trump.
- Teams are seats (0, 2) and (1, 3). Seat 0 leads the first trick.
- Players must follow the led suit when they can. Otherwise they may play any card.
- Spades cannot be led until a spade has been played in an earlier trick, unless the
  leader holds only spades.
- A round ends after all 13 tricks. Scoring is by tricks won per team.

This rule set starts directly in the PLAYING phase. Bidding is not part of it.
Move encoding: a card code such as "10H".
"""

from __future__ import annotations

import random
from dataclasses import replace

from src.engine.base_rules import (
    Card,
    GameState,
    Move,
    Phase,
    RuleSet,
    TrickEntry,
    deal_hands,
    standard_deck,
    suit_of,
)


class SpadesRules(RuleSet):
    name = "spades"
    seat_count = 4
    hand_size = 13

    TRUMP = "S"

    def deck(self) -> tuple[Card, ...]:
        return standard_deck()

    def initial_state(self, rng: random.Random) -> GameState:
        hands = deal_hands(rng, self.deck(), self.seat_count, self.hand_size)
        return GameState(
            phase=Phase.PLAYING,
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

    def team_of(self, seat: int) -> int:
        return seat % 2

    def legal_moves(self, state: GameState) -> tuple[Move, ...]:
        if state.phase != Phase.PLAYING:
            return ()
        return self._playable_cards(state)

    def apply_move(self, state: GameState, move: Move) -> GameState:
        if state.phase != Phase.PLAYING:
            raise ValueError(f"No moves are allowed in phase {state.phase.value}")
        return self._apply_card(state, move)

    def is_terminal(self, state: GameState) -> bool:
        return state.phase in (Phase.ROUND_OVER, Phase.GAME_OVER)

    def evaluate(self, state: GameState, seat: int) -> float:
        team = self.team_of(seat)
        mine = 0
        theirs = 0
        for index, tricks in enumerate(state.tricks_taken):
            if self.team_of(index) == team:
                mine += tricks
            else:
                theirs += tricks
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

        led = prev_state.led_suit()
        if led is None:
            return {}

        seat = prev_state.to_move
        if suit_of(move) == led:
            return {}
        return {seat: frozenset({led})}

    def _playable_cards(self, state: GameState) -> tuple[Card, ...]:
        seat = state.to_move
        hand = state.hands[seat]
        if not hand:
            return ()

        if not state.trick:
            return self._leadable_cards(hand, state.spades_broken)

        led = state.led_suit()
        if led is None:
            return tuple(hand)

        follow = tuple(card for card in hand if suit_of(card) == led)
        if follow:
            return follow
        return tuple(hand)

    def _leadable_cards(
        self,
        hand: tuple[Card, ...],
        spades_broken: bool,
    ) -> tuple[Card, ...]:
        if spades_broken:
            return tuple(hand)
        non_spades = tuple(card for card in hand if suit_of(card) != self.TRUMP)
        if non_spades:
            return non_spades
        return tuple(hand)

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
            return replace(next_state, phase=Phase.ROUND_OVER)
        return next_state


def _replace_hand(
    hands: tuple[tuple[Card, ...], ...],
    seat: int,
    hand: tuple[Card, ...],
) -> tuple[tuple[Card, ...], ...]:
    return tuple(hand if index == seat else current for index, current in enumerate(hands))


__all__ = ["SpadesRules"]
