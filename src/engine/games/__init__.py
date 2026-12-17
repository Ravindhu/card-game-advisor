"""Game registry.

get_ruleset() returns the RuleSet for a game name. When no name is given it reads
GAME_TYPE from the environment (or .env), defaulting to "callbreak".
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv

from src.engine.base_rules import RuleSet
from src.engine.games.callbreak import CallbreakRules
from src.engine.games.spades import SpadesRules

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GAME = "callbreak"
GAME_TYPE_ENV = "GAME_TYPE"

_REGISTRY: dict[str, Callable[[], RuleSet]] = {
    CallbreakRules.name: CallbreakRules,
    SpadesRules.name: SpadesRules,
}


def available_games() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def configured_game_name() -> str:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    value = os.getenv(GAME_TYPE_ENV, "").strip().lower()
    return value or DEFAULT_GAME


def get_ruleset(name: Optional[str] = None) -> RuleSet:
    """Return a new RuleSet instance for the game name.

    If name is None, the value of GAME_TYPE is used, defaulting to "callbreak".
    """
    game = (name if name is not None else configured_game_name()).strip().lower()
    factory = _REGISTRY.get(game)
    if factory is None:
        raise ValueError(
            f"Unknown game '{game}'. Supported games: {', '.join(available_games())}"
        )
    return factory()


__all__ = [
    "DEFAULT_GAME",
    "GAME_TYPE_ENV",
    "available_games",
    "configured_game_name",
    "get_ruleset",
    "CallbreakRules",
    "SpadesRules",
]
