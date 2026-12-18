"""13-card Indian Rummy rule set.

Rules implemented:
- Two 52-card decks plus two printed jokers (106 cards). Printed jokers are wild.
- Four players, each playing for themselves. Each player is dealt 13 cards.
- Seat 0 starts. On each turn a player draws one card, from the stock (DRAW_DECK)
  or from the top of the discard pile (DRAW_DISCARD), then discards one card or
  declares.
- A player who draws from the discard pile may not discard that same card on the
  same turn, unless a second copy of it is in hand.
- Jokers are never discarded.
- Melds: a set is 3 or 4 cards of one rank in different suits. A sequence is 3 or
  more consecutive cards of one suit, with the ace low or high (no wrap-around).
- A valid declaration needs every card in melds, at least one pure sequence (no
  jokers), and at least two sequences in total.
- A declaration is made by discarding the last card, with DECLARE:<card>.
- Scoring: the winner scores the sum of the other players' deadwood. Each other
  player loses their own deadwood. Card values: A = 1, 2 to 10 face value, J/Q/K = 10,
  and jokers = 0.
- If the stock runs out after a discard, the round ends with no winner and every
  player loses their deadwood.

Move encoding:
- "DRAW_DECK"
- "DRAW_DISCARD"
- "DISCARD:<card>", for example "DISCARD:9D"
- "DECLARE:<card>", for example "DECLARE:KS"

Extra game state, stored in GameState.extra:
- "drawn": True once the current player has drawn this turn.
- "picked": the card drawn from the discard pile this turn, or None.
"""

from __future__ import annotations

import functools
import math
import random
from dataclasses import replace
from itertools import combinations, product
from typing import Optional

from src.engine.base_rules import (
    SUITS,
    Card,
    GameState,
    Move,
    Phase,
    RuleSet,
    is_joker,
    rank_of,
    rank_value,
    suit_of,
)

DRAW_DECK = "DRAW_DECK"
DRAW_DISCARD = "DRAW_DISCARD"
DISCARD_PREFIX = "DISCARD:"
DECLARE_PREFIX = "DECLARE:"
DRAWN_KEY = "drawn"
PICKED_KEY = "picked"
INF = math.inf


def _sort_key(card: Card) -> tuple[str, int]:
    return suit_of(card), rank_value(card)


def _set_value(card: Card) -> int:
    """Rank used for set matching. Ace is 1, face cards are 11 to 13."""
    rank = rank_of(card)
    if rank == "A":
        return 1
    return rank_value(card)


def _deadwood_points(card: Card) -> int:
    if is_joker(card):
        return 0
    rank = rank_of(card)
    if rank == "A":
        return 1
    if rank in ("J", "Q", "K"):
        return 10
    return int(rank)


def _mask(indices: tuple[int, ...] | list[int]) -> int:
    value = 0
    for index in indices:
        value |= 1 << index
    return value


@functools.lru_cache(maxsize=None)
def _enumerate_melds(cards: tuple[Card, ...]) -> tuple[tuple[int, int, bool, bool], ...]:
    """Every valid meld in the hand.

    Each entry is (mask, jokers_used, is_pure, is_sequence). mask has one bit per
    natural card index. Jokers are counted in jokers_used, not in mask.
    """
    natural = [i for i, c in enumerate(cards) if not is_joker(c)]
    jokers = len(cards) - len(natural)
    melds: list[tuple[int, int, bool, bool]] = []

    by_value: dict[int, list[int]] = {}
    for i in natural:
        by_value.setdefault(_set_value(cards[i]), []).append(i)
    for indices in by_value.values():
        for size in (2, 3, 4):
            for combo in combinations(indices, size):
                if len({suit_of(cards[i]) for i in combo}) != size:
                    continue
                needed = max(0, 3 - size)
                if needed > jokers:
                    continue
                melds.append((_mask(combo), needed, False, False))

    for suit in SUITS:
        by_base: dict[int, list[int]] = {}
        for i in natural:
            if suit_of(cards[i]) == suit:
                by_base.setdefault(_set_value(cards[i]), []).append(i)

        for start in range(1, 15):
            for length in range(3, 14):
                end = start + length - 1
                if end > 14:
                    break
                values = list(range(start, end + 1))
                options = [
                    by_base.get(1 if value == 14 else value, []) + [None]
                    for value in values
                ]
                for picks in product(*options):
                    chosen = [p for p in picks if p is not None]
                    if len(chosen) < 2:
                        continue
                    needed = len(values) - len(chosen)
                    if needed > jokers:
                        continue
                    melds.append((_mask(chosen), needed, needed == 0, True))

    return tuple(melds)


@functools.lru_cache(maxsize=200_000)
def _min_deadwood(cards: tuple[Card, ...], require_declaration: bool) -> float:
    """Lowest deadwood points for a hand, given as sorted card codes.

    With require_declaration=False, unmatched natural cards count as deadwood and
    leftover jokers are free. With require_declaration=True, every natural card must
    be melded, no joker may be left over, and the melds must include a pure sequence
    and at least two sequences. The result is 0.0 for a valid declaration and INF
    otherwise.
    """
    natural = [i for i, c in enumerate(cards) if not is_joker(c)]
    jokers = len(cards) - len(natural)
    points = {i: _deadwood_points(cards[i]) for i in natural}

    by_lowest: dict[int, list[tuple[int, int, int, int]]] = {}
    for mask, used, pure, seq in _enumerate_melds(cards):
        lowest = (mask & -mask).bit_length() - 1
        by_lowest.setdefault(lowest, []).append((mask, used, int(pure), int(seq)))

    memo: dict[tuple[int, int, int, int, int], float] = {}

    def search(p: int, covered: int, jokers_left: int, seqs: int, pure: int) -> float:
        key = (p, covered, jokers_left, seqs, pure)
        if key in memo:
            return memo[key]

        while p < len(natural) and (covered >> natural[p]) & 1:
            p += 1

        if p == len(natural):
            if require_declaration and (jokers_left or seqs < 2 or pure < 1):
                result = INF
            else:
                result = 0.0
            memo[key] = result
            return result

        index = natural[p]
        best = INF
        if not require_declaration:
            best = points[index] + search(p + 1, covered, jokers_left, seqs, pure)
        for mask, used, is_pure, is_seq in by_lowest.get(index, ()):
            if mask & covered or used > jokers_left:
                continue
            value = search(
                p + 1,
                covered | mask,
                jokers_left - used,
                min(2, seqs + is_seq),
                min(1, pure + is_pure),
            )
            if value < best:
                best = value

        memo[key] = best
        return best

    return search(0, 0, jokers, 0, 0)


def _is_valid_declaration(hand: list[Card] | tuple[Card, ...]) -> bool:
    return _min_deadwood(tuple(sorted(hand)), True) == 0.0


def _remove_one(hand: tuple[Card, ...], card: Card) -> list[Card]:
    remaining = list(hand)
    remaining.remove(card)
    return remaining


def _replace_hand(
    hands: tuple[tuple[Card, ...], ...],
    seat: int,
    hand: tuple[Card, ...],
) -> tuple[tuple[Card, ...], ...]:
    return tuple(hand if index == seat else current for index, current in enumerate(hands))


class RummyRules(RuleSet):
    name = "rummy"
    seat_count = 4
    hand_size = 13
    max_hand_size = 14
    deck_copies = 2
    uses_jokers = True
    joker_count = 2

    def deck(self) -> tuple[Card, ...]:
        return self.build_deck()

    def initial_state(self, rng: random.Random) -> GameState:
        deck = list(self.deck())
        rng.shuffle(deck)

        size = self.hand_size
        hands = tuple(
            tuple(sorted(deck[seat * size : (seat + 1) * size], key=_sort_key))
            for seat in range(self.seat_count)
        )
        used = self.seat_count * size
        discard_top = deck[used]
        stock = tuple(deck[used + 1 :])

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
            stock=stock,
            discard_pile=(discard_top,),
            extra=((DRAWN_KEY, False), (PICKED_KEY, None)),
        )

    def legal_moves(self, state: GameState) -> tuple[Move, ...]:
        if state.phase != Phase.PLAYING:
            return ()

        seat = state.to_move
        hand = state.hands[seat]

        if not state.get_extra(DRAWN_KEY, False):
            moves: list[Move] = []
            if state.stock:
                moves.append(DRAW_DECK)
            if state.discard_pile:
                moves.append(DRAW_DISCARD)
            return tuple(moves)

        picked = state.get_extra(PICKED_KEY)
        moves = []
        distinct = sorted(set(hand), key=_sort_key)

        for card in distinct:
            if is_joker(card):
                continue
            if card == picked and hand.count(card) < 2:
                continue
            moves.append(f"{DISCARD_PREFIX}{card}")

        for card in distinct:
            if is_joker(card):
                continue
            remaining = _remove_one(hand, card)
            if _is_valid_declaration(remaining):
                moves.append(f"{DECLARE_PREFIX}{card}")

        return tuple(moves)

    def apply_move(self, state: GameState, move: Move) -> GameState:
        if state.phase != Phase.PLAYING:
            raise ValueError(f"No moves are allowed in phase {state.phase.value}")
        if move not in self.legal_moves(state):
            raise ValueError(f"Illegal move {move!r} for seat {state.to_move}")

        seat = state.to_move

        if move == DRAW_DECK:
            card = state.stock[-1]
            hands = _replace_hand(state.hands, seat, state.hands[seat] + (card,))
            return replace(state, hands=hands, stock=state.stock[:-1]).with_extra(
                DRAWN_KEY, True
            )

        if move == DRAW_DISCARD:
            card = state.discard_pile[-1]
            hands = _replace_hand(state.hands, seat, state.hands[seat] + (card,))
            drawn = replace(
                state,
                hands=hands,
                discard_pile=state.discard_pile[:-1],
            )
            return drawn.with_extra(DRAWN_KEY, True).with_extra(PICKED_KEY, card)

        is_declare = move.startswith(DECLARE_PREFIX)
        prefix = DECLARE_PREFIX if is_declare else DISCARD_PREFIX
        card = move[len(prefix):]

        hand = _remove_one(state.hands[seat], card)
        hands = _replace_hand(state.hands, seat, tuple(hand))
        discard = state.discard_pile + (card,)

        if is_declare:
            scores = self._round_scores(hands, winner=seat)
            finished = replace(
                state,
                hands=hands,
                discard_pile=discard,
                phase=Phase.ROUND_OVER,
                cumulative_scores=scores,
            )
            return finished.with_extra(DRAWN_KEY, False).with_extra(PICKED_KEY, None)

        next_state = replace(
            state,
            hands=hands,
            discard_pile=discard,
            to_move=(seat + 1) % self.seat_count,
        )
        next_state = next_state.with_extra(DRAWN_KEY, False).with_extra(PICKED_KEY, None)

        if not next_state.stock:
            scores = self._round_scores(hands, winner=None)
            return replace(
                next_state,
                phase=Phase.ROUND_OVER,
                cumulative_scores=scores,
            )
        return next_state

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
        """Rummy does not reveal suit voids through play, so nothing is inferred."""
        return {}

    def deadwood(self, hand: tuple[Card, ...] | list[Card]) -> float:
        """Lowest deadwood points for a hand after melds are formed."""
        return _min_deadwood(tuple(sorted(hand)), False)

    def _round_scores(
        self,
        hands: tuple[tuple[Card, ...], ...],
        winner: Optional[int],
    ) -> tuple[float, ...]:
        """Cumulative scores after this round. Winner gets opponents' deadwood, others lose their own."""
        deadwood = [self.deadwood(hand) for hand in hands]
        gains = [0.0] * self.seat_count
        for seat in range(self.seat_count):
            if winner is not None and seat == winner:
                gains[seat] = sum(
                    deadwood[other] for other in range(self.seat_count) if other != winner
                )
            else:
                gains[seat] = -deadwood[seat]
        return tuple(float(value) for value in gains)


__all__ = ["RummyRules", "DRAW_DECK", "DRAW_DISCARD", "DISCARD_PREFIX", "DECLARE_PREFIX"]
