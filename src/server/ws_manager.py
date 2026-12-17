"""WebSocket broadcaster for the duplicate advisor dashboard.

Pushes state to every connected browser client:
- status: connection and pipeline status
- board_state: mirrored board, unseen card count
- solver_top: Push #1, local solver's top moves (~100 ms after turn start)
- claude_advice: Push #2, Claude's explanation and risk note (~900 ms after turn start)

The latest message of each type is replayed to clients that connect later,
so a refreshed browser shows the current state immediately.
All broadcast methods must be called from the asyncio event loop that runs the server.
Payloads must be JSON-serializable (convert numpy values to plain Python types first).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Awaitable, Callable, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

MSG_STATUS = "status"
MSG_BOARD = "board_state"
MSG_SOLVER_TOP = "solver_top"
MSG_CLAUDE_ADVICE = "claude_advice"

CLIENT_MSG_MANUAL_OVERRIDE = "manual_override"

ClientMessageHandler = Callable[[dict[str, Any]], Awaitable[None]]

DEFAULT_SEND_TIMEOUT_S = 2.0
WEBSOCKET_PATH = "/ws"


class ConnectionManager:
    """Tracks dashboard clients and broadcasts JSON envelopes to them."""

    def __init__(
        self,
        on_client_message: Optional[ClientMessageHandler] = None,
        send_timeout_s: float = DEFAULT_SEND_TIMEOUT_S,
    ) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._seq = 0
        self._latest: dict[str, dict[str, Any]] = {}
        self._on_client_message = on_client_message
        self._send_timeout_s = send_timeout_s

    @property
    def client_count(self) -> int:
        return len(self._connections)

    async def handle(self, ws: WebSocket) -> None:
        """Serve one dashboard client until it disconnects."""
        await ws.accept()
        async with self._lock:
            self._connections.add(ws)
            replay = sorted(self._latest.values(), key=lambda env: env["seq"])
        logger.info("Dashboard client connected (%d total)", self.client_count)

        try:
            for envelope in replay:
                if not await self._send(ws, envelope):
                    return
            while True:
                raw = await ws.receive_text()
                await self._dispatch_client(raw)
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("Dashboard client connection failed")
        finally:
            async with self._lock:
                self._connections.discard(ws)
            logger.info("Dashboard client disconnected (%d total)", self.client_count)

    async def broadcast(self, msg_type: str, payload: dict[str, Any]) -> None:
        """Send one envelope to every connected client and remember it for replay."""
        self._seq += 1
        envelope = {
            "type": msg_type,
            "seq": self._seq,
            "ts_ms": int(time.time() * 1000),
            "payload": payload,
        }

        async with self._lock:
            self._latest[msg_type] = envelope
            targets = list(self._connections)

        if not targets:
            return

        results = await asyncio.gather(*(self._send(ws, envelope) for ws in targets))
        dead = [ws for ws, ok in zip(targets, results) if not ok]
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)
            logger.info("Removed %d unresponsive dashboard client(s)", len(dead))

    async def push_status(self, state: str, detail: str = "") -> None:
        await self.broadcast(MSG_STATUS, {"state": state, "detail": detail})

    async def push_board_state(self, board: dict[str, Any]) -> None:
        """Mirrored board: my_hand, table_cards, discard_top, active_seat, is_my_turn, unseen_count."""
        await self.broadcast(MSG_BOARD, board)

    async def push_solver_top(self, top_moves: list[dict[str, Any]]) -> None:
        """Push #1: list of {move, win_prob, ev}, best move first."""
        for item in top_moves:
            if not {"move", "win_prob", "ev"} <= item.keys():
                raise ValueError(f"solver_top entry missing required keys: {item}")
        await self.broadcast(MSG_SOLVER_TOP, {"top_moves": top_moves})

    async def push_claude_advice(self, advice: dict[str, Any]) -> None:
        """Push #2: {recommended_move, reason, risk_warning, fallback}."""
        if "recommended_move" not in advice or "reason" not in advice:
            raise ValueError("claude_advice requires recommended_move and reason")
        await self.broadcast(MSG_CLAUDE_ADVICE, advice)

    async def _send(self, ws: WebSocket, envelope: dict[str, Any]) -> bool:
        try:
            await asyncio.wait_for(
                ws.send_text(json.dumps(envelope, separators=(",", ":"))),
                timeout=self._send_timeout_s,
            )
            return True
        except Exception:
            logger.debug("Failed to send %s to a dashboard client", envelope["type"])
            return False

    async def _dispatch_client(self, raw: str) -> None:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed message from dashboard client")
            return
        if not isinstance(message, dict):
            logger.warning("Ignoring non-object message from dashboard client")
            return
        if self._on_client_message is None:
            return
        try:
            await self._on_client_message(message)
        except Exception:
            logger.exception("Handler failed for client message type %r", message.get("type"))


def register_websocket_route(
    app: FastAPI,
    manager: ConnectionManager,
    path: str = WEBSOCKET_PATH,
) -> None:
    """Attach the dashboard WebSocket endpoint to a FastAPI app."""

    @app.websocket(path)
    async def dashboard_socket(websocket: WebSocket) -> None:
        await manager.handle(websocket)


__all__ = [
    "ConnectionManager",
    "register_websocket_route",
    "MSG_STATUS",
    "MSG_BOARD",
    "MSG_SOLVER_TOP",
    "MSG_CLAUDE_ADVICE",
    "CLIENT_MSG_MANUAL_OVERRIDE",
]
