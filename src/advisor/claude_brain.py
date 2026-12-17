"""Claude strategy advisor (Tier 2 of the two-tier advisor).

The local solver always produces the move ranking first. This module decides whether
Claude adds value and, if so, asks Claude for a short explanation and risk note.

Claude is skipped when:
- there is only one legal move, or
- the solver's top move has win_prob >= 0.95.

Claude's answer is returned as structured output through a forced tool call. Its
recommended_move must appear in legal_moves. If it does not, the solver's top move is
used and fallback is set to True. Timeouts and API errors also return the solver's top
move, without the fallback flag.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

from anthropic import APIError, AsyncAnthropic

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"
SOLVER_CONFIDENT_WIN_PROB = 0.95
API_TIMEOUT_S = 3.0
MAX_TOKENS = 300
MAX_TEXT_CHARS = 300

ADVICE_TOOL_NAME = "record_move_advice"
ADVICE_TOOL: dict[str, Any] = {
    "name": ADVICE_TOOL_NAME,
    "description": (
        "Record the recommended move from the legal moves, a short reason, and an optional risk warning."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "recommended_move": {
                "type": "string",
                "description": "Exactly one entry from legal_moves.",
            },
            "reason": {
                "type": "string",
                "description": "Why this move is good, in under 40 words.",
            },
            "risk_warning": {
                "type": ["string", "null"],
                "description": "One sentence on the main risk, or null if there is none.",
            },
        },
        "required": ["recommended_move", "reason", "risk_warning"],
        "additionalProperties": False,
    },
}

SYSTEM_PROMPT = (
    "You are a card game strategy advisor. You receive the local player's visible cards, "
    "the cards on the table, the legal moves, and the solver's ranking of moves with win "
    "probabilities. Choose exactly one move from legal_moves and record it with the "
    f"{ADVICE_TOOL_NAME} tool. Never recommend a move that is not in legal_moves. Keep the "
    "reason under 40 words and the risk warning to one sentence, or null."
)


@dataclass(frozen=True)
class AdvisorContext:
    game_name: str
    game_phase: str
    my_hand: tuple[str, ...]
    table: tuple[str, ...]
    discard_top: Optional[str]
    legal_moves: tuple[str, ...]
    solver_top_3: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Advice:
    recommended_move: str
    reason: str
    risk_warning: Optional[str]
    fallback: bool
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_move": self.recommended_move,
            "reason": self.reason,
            "risk_warning": self.risk_warning,
            "fallback": self.fallback,
            "source": self.source,
        }


def build_payload(ctx: AdvisorContext) -> dict[str, Any]:
    return {
        "game": ctx.game_name,
        "phase": ctx.game_phase,
        "my_hand": list(ctx.my_hand),
        "table": list(ctx.table),
        "discard_top": ctx.discard_top,
        "legal_moves": list(ctx.legal_moves),
        "solver_top_3": [
            {
                "move": entry["move"],
                "win_prob": entry["win_prob"],
                "ev": entry["ev"],
            }
            for entry in ctx.solver_top_3
        ],
    }


def _truncate(text: str) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= MAX_TEXT_CHARS:
        return cleaned
    return cleaned[: MAX_TEXT_CHARS - 1].rstrip() + "…"


def _validate_tool_input(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Advice tool input is not an object")

    move = data.get("recommended_move")
    reason = data.get("reason")
    risk = data.get("risk_warning")

    if not isinstance(move, str) or not move.strip():
        raise ValueError("recommended_move must be a non-empty string")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    if risk is not None and not isinstance(risk, str):
        raise ValueError("risk_warning must be a string or null")

    return {
        "recommended_move": move.strip().upper(),
        "reason": _truncate(reason),
        "risk_warning": _truncate(risk) if risk and risk.strip() else None,
    }


class ClaudeBrain:
    """Asynchronous, gated Claude advisor. Safe to call from the event loop."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        client: Optional[AsyncAnthropic] = None,
        timeout_s: float = API_TIMEOUT_S,
        model: str = MODEL,
    ) -> None:
        self._timeout_s = timeout_s
        self._model = model
        self._client: Optional[AsyncAnthropic] = client

        if self._client is None:
            key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY", "").strip()
            if key:
                self._client = AsyncAnthropic(api_key=key, max_retries=1, timeout=timeout_s)
            else:
                logger.warning("ANTHROPIC_API_KEY is not set; Claude advice is disabled")

    @classmethod
    def from_env(cls) -> "ClaudeBrain":
        return cls()

    @property
    def enabled(self) -> bool:
        return self._client is not None

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    async def advise(self, ctx: AdvisorContext) -> Advice:
        legal = ctx.legal_moves
        if not legal:
            raise ValueError("Cannot advise without legal moves")

        top = ctx.solver_top_3[0] if ctx.solver_top_3 else None
        solver_move = top["move"] if top is not None and top["move"] in legal else legal[0]

        if len(legal) == 1:
            return Advice(
                recommended_move=legal[0],
                reason="Only one legal move is available.",
                risk_warning=None,
                fallback=False,
                source="solver",
            )

        if top is not None and float(top["win_prob"]) >= SOLVER_CONFIDENT_WIN_PROB:
            return Advice(
                recommended_move=solver_move,
                reason="The solver is highly confident in this move.",
                risk_warning=None,
                fallback=False,
                source="solver",
            )

        if self._client is None:
            return self._unavailable(solver_move, "Claude advice is disabled; showing the solver's top move.")

        try:
            raw = await asyncio.wait_for(self._request(ctx), timeout=self._timeout_s)
        except asyncio.TimeoutError:
            logger.warning("Claude advice timed out after %.1fs", self._timeout_s)
            return self._unavailable(solver_move, "Claude did not answer in time; showing the solver's top move.")
        except APIError as exc:
            logger.warning("Claude API error: %s", type(exc).__name__)
            return self._unavailable(solver_move, "Claude is unavailable; showing the solver's top move.")
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning("Claude advice could not be parsed: %s", exc)
            return self._unavailable(solver_move, "Claude's answer could not be read; showing the solver's top move.")

        move = raw["recommended_move"]
        if move not in legal:
            logger.warning("Claude recommended an illegal move; using solver's top move")
            return Advice(
                recommended_move=solver_move,
                reason="Claude suggested a move that is not legal, so the solver's top move is shown.",
                risk_warning=None,
                fallback=True,
                source="fallback",
            )

        return Advice(
            recommended_move=move,
            reason=raw["reason"],
            risk_warning=raw["risk_warning"],
            fallback=False,
            source="claude",
        )

    async def _request(self, ctx: AdvisorContext) -> dict[str, Any]:
        assert self._client is not None
        payload = build_payload(ctx)
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=MAX_TOKENS,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=[ADVICE_TOOL],
            tool_choice={"type": "tool", "name": ADVICE_TOOL_NAME},
            messages=[
                {
                    "role": "user",
                    "content": json.dumps(payload, separators=(",", ":")),
                }
            ],
        )

        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == ADVICE_TOOL_NAME:
                return _validate_tool_input(block.input)

        raise ValueError("Claude response did not include the advice tool result")

    @staticmethod
    def _unavailable(move: str, reason: str) -> Advice:
        return Advice(
            recommended_move=move,
            reason=reason,
            risk_warning=None,
            fallback=False,
            source="solver",
        )


__all__ = [
    "AdvisorContext",
    "Advice",
    "ClaudeBrain",
    "build_payload",
    "MODEL",
    "SOLVER_CONFIDENT_WIN_PROB",
]
