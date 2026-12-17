"""Headless self-play evaluation: Pure solver vs. Solver + Claude.

Run from the project root:
    python tests/self_play_eval.py --rounds 20 --seed 7

Each round is a complete game round between two sides. Side 0 is the even seats
(0, 2) and side 1 is the odd seats (1, 3). The Claude-enabled side alternates between
rounds, so both sides play both positions.

Every decision uses the same belief-based solver. The Claude side also asks
ClaudeBrain for advice when the same gate used by the live pipeline would allow it.
Claude calls are capped by --max-api-calls.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import statistics
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.advisor.claude_brain import (  # noqa: E402
    SOLVER_CONFIDENT_WIN_PROB,
    AdvisorContext,
    ClaudeBrain,
)
from src.engine.base_rules import Card, GameState, Phase, RuleSet  # noqa: E402
from src.engine.belief_state import BeliefState  # noqa: E402
from src.engine.games import get_ruleset  # noqa: E402
from src.solver.ismcts import DEFAULT_BUDGET_MS, ISMCTSSolver  # noqa: E402

DEFAULT_ROUNDS = 10
DEFAULT_SEED = 1
DEFAULT_MAX_API_CALLS = 200
PURE_NAME = "Pure solver"
CLAUDE_NAME = "Solver + Claude"


@dataclass
class SideStats:
    name: str
    wins: int = 0
    decisions: int = 0
    api_calls: int = 0
    latencies_ms: list[float] = field(default_factory=list)


@dataclass
class EvalResult:
    pure: SideStats
    claude: SideStats
    draws: int = 0
    rounds: int = 0


def build_belief(
    ruleset: RuleSet,
    state: GameState,
    seat: int,
    played: list[tuple[int, Card]],
    voids: dict[int, set[str]],
) -> BeliefState:
    """Belief for one seat, built only from information that seat is allowed to have."""
    public = replace(state, hands=((),) * ruleset.seat_count)
    belief = BeliefState(ruleset, seat, state.hands[seat], public, played)
    for void_seat, suits in voids.items():
        for suit in suits:
            belief.add_void(void_seat, suit)
    return belief


async def play_round(
    ruleset: RuleSet,
    solver: ISMCTSSolver,
    brain: ClaudeBrain,
    rng: random.Random,
    side_stats: dict[int, SideStats],
    claude_parity: int,
    max_api_calls: int,
) -> GameState:
    """Play one complete round. Returns the final state."""
    state = ruleset.initial_state(rng)
    played: list[tuple[int, Card]] = []
    voids: dict[int, set[str]] = {}

    while not ruleset.is_terminal(state):
        seat = state.to_move
        legal = ruleset.legal_moves(state)
        if not legal:
            break

        stat = side_stats[seat % 2]
        is_claude_side = (seat % 2) == claude_parity

        if len(legal) == 1:
            move = legal[0]
        else:
            started = time.perf_counter()
            belief = build_belief(ruleset, state, seat, played, voids)
            result = await asyncio.to_thread(
                solver.solve, belief, random.Random(rng.getrandbits(32))
            )
            total_ms = (time.perf_counter() - started) * 1000.0
            ranked = result.ranked
            move = ranked[0].move if ranked else rng.choice(legal)
            stat.decisions += 1

            should_ask_claude = (
                is_claude_side
                and brain.enabled
                and state.phase == Phase.PLAYING
                and bool(ranked)
                and ranked[0].win_prob < SOLVER_CONFIDENT_WIN_PROB
                and stat.api_calls < max_api_calls
            )
            if should_ask_claude:
                stat.api_calls += 1
                context = AdvisorContext(
                    game_name=ruleset.name,
                    game_phase=state.phase.value,
                    my_hand=tuple(state.hands[seat]),
                    table=tuple(entry.card for entry in state.trick),
                    discard_top=None,
                    legal_moves=tuple(legal),
                    solver_top_3=tuple(result.top_3),
                )
                claude_started = time.perf_counter()
                advice = await brain.advise(context)
                total_ms += (time.perf_counter() - claude_started) * 1000.0
                if advice.recommended_move in legal:
                    move = advice.recommended_move

            stat.latencies_ms.append(total_ms)

        previous = state
        state = ruleset.apply_move(state, move)
        if previous.phase == Phase.PLAYING:
            played.append((seat, move))
            for void_seat, suits in ruleset.infer_voids(previous, move, state).items():
                voids.setdefault(void_seat, set()).update(suits)

    return state


def side_value(ruleset: RuleSet, state: GameState, parity: int) -> float:
    seats = [seat for seat in range(ruleset.seat_count) if seat % 2 == parity]
    return statistics.fmean(ruleset.evaluate(state, seat) for seat in seats)


async def run_eval(
    ruleset: RuleSet,
    brain: ClaudeBrain,
    rounds: int,
    seed: int,
    budget_ms: float,
    max_api_calls: int,
) -> EvalResult:
    rng = random.Random(seed)
    solver = ISMCTSSolver(ruleset, budget_ms=budget_ms, rng=random.Random(seed + 1))
    pure = SideStats(PURE_NAME)
    claude = SideStats(CLAUDE_NAME)
    draws = 0

    try:
        for round_index in range(rounds):
            claude_parity = round_index % 2
            pure_parity = 1 - claude_parity
            side_stats = {claude_parity: claude, pure_parity: pure}

            final = await play_round(
                ruleset,
                solver,
                brain,
                rng,
                side_stats,
                claude_parity,
                max_api_calls,
            )

            claude_value = side_value(ruleset, final, claude_parity)
            pure_value = side_value(ruleset, final, pure_parity)
            if abs(claude_value - pure_value) < 1e-9:
                draws += 1
                outcome = "draw"
            elif claude_value > pure_value:
                claude.wins += 1
                outcome = "claude side"
            else:
                pure.wins += 1
                outcome = "pure side"

            print(
                f"Round {round_index + 1}/{rounds}: winner {outcome} "
                f"(claude seats {'even' if claude_parity == 0 else 'odd'})"
            )
    finally:
        await brain.close()

    return EvalResult(pure=pure, claude=claude, draws=draws, rounds=rounds)


def print_report(
    result: EvalResult,
    game: str,
    seed: int,
    budget_ms: float,
    brain_enabled: bool,
    max_api_calls: int,
) -> None:
    rounds = result.rounds
    print()
    print(f"Game: {game}   Rounds: {rounds}   Seed: {seed}   Solver budget: {budget_ms:.0f} ms")
    if not brain_enabled:
        print("Claude is disabled (ANTHROPIC_API_KEY not set); the Claude side used the solver only.")
    print(f"Claude API call cap: {max_api_calls}")
    print()

    header = f"{'Config':<18}{'Wins':>6}{'Win rate':>10}{'Decisions':>11}{'Avg turn ms':>13}{'Claude calls':>14}"
    print(header)
    print("-" * len(header))
    for stats in (result.pure, result.claude):
        win_rate = (stats.wins / rounds * 100.0) if rounds else 0.0
        avg_ms = statistics.fmean(stats.latencies_ms) if stats.latencies_ms else 0.0
        print(
            f"{stats.name:<18}{stats.wins:>6}{win_rate:>9.1f}%"
            f"{stats.decisions:>11}{avg_ms:>13.1f}{stats.api_calls:>14}"
        )
    print()
    print(f"Draws: {result.draws}")


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser(description="Self-play evaluation: pure solver vs. solver + Claude")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="number of rounds to play")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed for reproducible deals")
    parser.add_argument("--game", type=str, default=None, help="callbreak or spades (default: GAME_TYPE)")
    parser.add_argument(
        "--budget-ms",
        type=float,
        default=DEFAULT_BUDGET_MS,
        help="solver time budget per decision in milliseconds",
    )
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=DEFAULT_MAX_API_CALLS,
        help="maximum Claude API calls for the Claude side over the whole run",
    )
    args = parser.parse_args(argv)

    if args.rounds < 1:
        print("--rounds must be at least 1")
        return 1
    if args.budget_ms <= 0:
        print("--budget-ms must be positive")
        return 1
    if args.max_api_calls < 0:
        print("--max-api-calls must not be negative")
        return 1

    logging.basicConfig(level="WARNING", format="%(levelname)s %(name)s: %(message)s")

    try:
        ruleset = get_ruleset(args.game)
    except ValueError as exc:
        print(str(exc))
        return 1

    brain = ClaudeBrain.from_env()
    result = asyncio.run(
        run_eval(
            ruleset,
            brain,
            rounds=args.rounds,
            seed=args.seed,
            budget_ms=args.budget_ms,
            max_api_calls=args.max_api_calls,
        )
    )
    print_report(
        result,
        game=ruleset.name,
        seed=args.seed,
        budget_ms=args.budget_ms,
        brain_enabled=brain.enabled,
        max_api_calls=args.max_api_calls,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
