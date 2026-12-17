"""Game-agnostic Information-Set MCTS solver.

Each iteration samples one hidden deal from the BeliefState (determinization), selects
a root move with UCB1, plays it, and finishes the round with random rollouts. The
solver stops when the time budget is spent, so it returns in about the budget.

Output:
- win_prob: mean rollout value in [0, 1] for the local seat's team
- ev: signed expected edge, 2 * win_prob - 1, in [-1, 1]
- solver_top_3: up to three visited moves, best first

Moves are visited in round-robin order before UCB takes over, so every legal move is
evaluated at least once whenever the budget allows.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.engine.base_rules import GameState, Move, RuleSet
from src.engine.belief_state import BeliefState

logger = logging.getLogger(__name__)

DEFAULT_BUDGET_MS = 45.0
DEFAULT_EXPLORATION = 0.8
DEFAULT_ROLLOUT_LIMIT = 400
MAX_DETERMINIZE_FAILURES = 20
TOP_N = 3


@dataclass
class _MoveStats:
    total: float = 0.0
    visits: int = 0

    @property
    def mean(self) -> float:
        return self.total / self.visits if self.visits else 0.0

    def add(self, value: float) -> None:
        self.total += value
        self.visits += 1


@dataclass(frozen=True)
class MoveResult:
    move: Move
    win_prob: float
    ev: float
    visits: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "move": self.move,
            "win_prob": round(self.win_prob, 3),
            "ev": round(self.ev, 3),
        }


@dataclass(frozen=True)
class SolverResult:
    ranked: tuple[MoveResult, ...]
    iterations: int
    determinize_failures: int
    elapsed_ms: float
    budget_ms: float = field(default=DEFAULT_BUDGET_MS)

    @property
    def top_3(self) -> list[dict[str, Any]]:
        return [result.to_dict() for result in self.ranked[:TOP_N]]


class ISMCTSSolver:
    """Time-bounded determinized UCB search over the local player's legal moves."""

    def __init__(
        self,
        ruleset: RuleSet,
        budget_ms: float = DEFAULT_BUDGET_MS,
        exploration: float = DEFAULT_EXPLORATION,
        rollout_limit: int = DEFAULT_ROLLOUT_LIMIT,
        rng: Optional[random.Random] = None,
    ) -> None:
        if budget_ms <= 0:
            raise ValueError("budget_ms must be positive")
        if exploration < 0:
            raise ValueError("exploration must not be negative")
        if rollout_limit < 1:
            raise ValueError("rollout_limit must be at least 1")

        self._ruleset = ruleset
        self._budget_ms = budget_ms
        self._exploration = exploration
        self._rollout_limit = rollout_limit
        self._rng = rng or random.Random()

    @property
    def budget_ms(self) -> float:
        return self._budget_ms

    def solve(
        self,
        belief: BeliefState,
        rng: Optional[random.Random] = None,
    ) -> SolverResult:
        active_rng = rng or self._rng
        if belief.public_state.to_move != belief.my_seat:
            raise ValueError("The solver only runs on the local player's turn")

        start = time.perf_counter()
        deadline = start + self._budget_ms / 1000.0

        stats: dict[Move, _MoveStats] = {}
        root_moves: tuple[Move, ...] = ()
        iterations = 0
        failures = 0

        while True:
            try:
                sample = belief.determinize(active_rng)
            except RuntimeError:
                failures += 1
                logger.debug("Determinization failed (%d so far)", failures)
                if failures >= MAX_DETERMINIZE_FAILURES:
                    raise
                if time.perf_counter() >= deadline and iterations > 0:
                    break
                continue

            if not root_moves:
                root_moves = self._ruleset.legal_moves(sample)
                if not root_moves:
                    return self._empty_result(start, failures)
                stats = {move: _MoveStats() for move in root_moves}

            move = self._select(root_moves, stats)
            value = self._simulate(sample, move, belief.my_seat, active_rng)
            stats[move].add(value)
            iterations += 1

            if time.perf_counter() >= deadline and iterations > 0:
                break

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        ranked = self._rank(stats)
        return SolverResult(
            ranked=ranked,
            iterations=iterations,
            determinize_failures=failures,
            elapsed_ms=round(elapsed_ms, 3),
            budget_ms=self._budget_ms,
        )

    def solver_top_3(
        self,
        belief: BeliefState,
        rng: Optional[random.Random] = None,
    ) -> list[dict[str, Any]]:
        return self.solve(belief, rng).top_3

    def _select(self, root_moves: tuple[Move, ...], stats: dict[Move, _MoveStats]) -> Move:
        for move in root_moves:
            if stats[move].visits == 0:
                return move

        total_visits = sum(stats[move].visits for move in root_moves)
        log_total = math.log(total_visits)
        best_move = root_moves[0]
        best_score = -math.inf
        for move in root_moves:
            entry = stats[move]
            bonus = self._exploration * math.sqrt(log_total / entry.visits)
            score = entry.mean + bonus
            if score > best_score:
                best_score = score
                best_move = move
        return best_move

    def _simulate(
        self,
        sample: GameState,
        move: Move,
        seat: int,
        rng: random.Random,
    ) -> float:
        state = self._ruleset.apply_move(sample, move)
        for _ in range(self._rollout_limit):
            if self._ruleset.is_terminal(state):
                break
            options = self._ruleset.legal_moves(state)
            if not options:
                break
            state = self._ruleset.apply_move(state, rng.choice(options))

        if not self._ruleset.is_terminal(state):
            return 0.5
        value = self._ruleset.evaluate(state, seat)
        return min(1.0, max(0.0, value))

    def _rank(self, stats: dict[Move, _MoveStats]) -> tuple[MoveResult, ...]:
        results = [
            MoveResult(
                move=move,
                win_prob=entry.mean,
                ev=2.0 * entry.mean - 1.0,
                visits=entry.visits,
            )
            for move, entry in stats.items()
            if entry.visits > 0
        ]
        results.sort(key=lambda result: (-result.win_prob, -result.visits, result.move))
        return tuple(results)

    def _empty_result(self, start: float, failures: int) -> SolverResult:
        return SolverResult(
            ranked=(),
            iterations=0,
            determinize_failures=failures,
            elapsed_ms=round((time.perf_counter() - start) * 1000.0, 3),
            budget_ms=self._budget_ms,
        )


__all__ = [
    "ISMCTSSolver",
    "MoveResult",
    "SolverResult",
    "DEFAULT_BUDGET_MS",
]
