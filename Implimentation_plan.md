# Wireless Android + Laptop Card Game Advisor & Duplicate UI — Implementation Guide

## 1. System Overview & Architecture

This system pairs an untethered **Android Play Device (Device A)** with a **Laptop Worker & Duplicate UI Host (Device B)** over 5GHz Wi-Fi, backed by the **Claude API** for strategic synthesis and rare visual fallback.

```text
┌───────────────────────────────────────────────────────────────────┐
│ DEVICE A: ANDROID PHONE (Main Play Device)                        │
│  • Runs Private Cloud Card Game                                   │
│  • Connected to 5GHz Wi-Fi / Laptop Hotspot                       │
│  • Wireless Debugging enabled (Zero overlays)                     │
└─────────────────────────────────┬─────────────────────────────────┘
                                  │ 5GHz Wi-Fi (Wireless ADB + scrcpy)
                                  │ H.264 stream (1080p max, 15 FPS, 4Mbps)
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│ DEVICE B: LAPTOP (Worker Engine + Duplicate UI Host)              │
│                                                                   │
│  [1. Wireless Ingest] ──► scrcpy / PyAV stream + Watchdog         │
│         │                                                         │
│  [2. Perception]      ──► OpenCV Template Match / Mini-YOLO       │
│         │                 └─► Low confidence? ──► Claude Vision   │
│         │                                                         │
│  [3. State Diff]      ──► 2-frame debounce + JSON SHA-256 hash    │
│         │                                                         │
│  [4. Belief Engine]   ──► Known cards, unseen pool, legal moves   │
│         │                                                         │
│  [5. Two-Tier Advisor]                                            │
│         ├─► Tier 1: Local Solver (ISMCTS / Expectimax) [<50ms]    │
│         └─► Tier 2: Claude API (Structured JSON)       [~800ms]   │
└───────────────┬───────────────────────────────────┬───────────────┘
                │                                   │
                ▼                                   ▼
┌───────────────────────────────┐   ┌───────────────────────────────┐
│ CLOUD: CLAUDE API             │   │ [6. DUPLICATE ADVISOR UI]     │
│  • Sonnet: Move check/reason  │   │  • FastAPI + WebSockets       │
│  • Vision: Messy UI rescue    │──►│  • http://localhost:8000      │
└───────────────────────────────┘   │  • Live board + Move + Risks  │
                                    └───────────────────────────────┘
```

---

## 2. Project Directory Structure

```text
card-game-advisor/
├── README.md
├── requirements.txt
├── .env                         # ANTHROPIC_API_KEY, PHONE_IP, ADB_PORT
├── config/
│   ├── rois.json                # Normalized screen crop coordinates (hand, table, discard)
│   └── templates/               # Cropped rank/suit PNG templates (AS.png, KH.png, etc.)
├── src/
│   ├── main.py                  # Async orchestrator & FastAPI server entrypoint
│   ├── capture/
│   │   ├── adb_watchdog.py      # Auto-reconnects Wireless ADB if stream stalls
│   │   └── stream_reader.py     # Headless scrcpy / PyAV frame grabber into RAM
│   ├── vision/
│   │   ├── detector.py          # OpenCV template matcher / YOLO inference
│   │   └── claude_vision.py     # Rare fallback parser when local confidence < 0.80
│   ├── engine/
│   │   ├── reconciler.py        # 2-frame animation debouncer & JSON state diffing
│   │   ├── belief_state.py      # Tracks known cards, unseen deck pool, turn order
│   │   └── rules.py             # Game-specific legal move generator & state transitions
│   ├── solver/
│   │   └── ismcts.py            # Information-Set MCTS / Determinized Expectimax solver
│   ├── advisor/
│   │   └── claude_brain.py      # Compact JSON prompt, Structured Output, move validator
│   └── server/
│       ├── ws_manager.py        # WebSocket broadcaster (Push #1 Solver, Push #2 Claude)
│       └── static/
│           └── index.html       # Duplicate Board UI + Move Highlight + Manual Override
└── tests/
    └── self_play_eval.py        # Headless evaluation: Pure Solver vs. Solver + Claude
```

---

## 3. Environment & Wireless Setup

### Prerequisites (Laptop / Device B)
1. Install **Python 3.11+**, **ADB (Android Platform Tools)**, and **`scrcpy`**.
2. Install Python dependencies (`requirements.txt`):
   ```text
   fastapi
   uvicorn[standard]
   websockets
   opencv-python-headless
   numpy
   av
   anthropic
   pydantic
   python-dotenv
   ```

### Android Wireless Configuration (Device A)
1. Connect both Android and Laptop to the **same 5GHz Wi-Fi network** (or use the Laptop's Wi-Fi hotspot).
2. Enable **Developer Options** → turn on **Stay awake** and **Wireless debugging**.
3. Pair once from Laptop terminal:
   ```bash
   adb pair <PHONE_IP>:<PAIRING_PORT>
   adb connect <PHONE_IP>:<ADB_PORT>
   ```
4. Verify low-latency headless capture settings:
   ```bash
   scrcpy --no-display --max-size 1080 --max-fps 15 --video-bit-rate 4M
   ```

---

## 4. Core Data Contracts (JSON Schemas)

Keep payloads minimal so local diffing is instant and Claude API token usage stays under ~400 tokens per turn.

### A. `ObservedState` (Output of Vision Layer)
```json
{
  "timestamp_ms": 1734432000120,
  "confidence": 0.96,
  "is_my_turn": true,
  "my_hand": ["AS", "KH", "10D", "7C", "2S"],
  "table_cards": ["9S", "JS"],
  "discard_top": "4H",
  "active_seat": 0
}
```

### B. `AdvisorPayload` (Sent to Claude API)
```json
{
  "game_phase": "midgame",
  "my_hand": ["AS", "KH", "10D", "7C", "2S"],
  "table": ["9S", "JS"],
  "unseen_high_cards": ["KS", "QS", "AH", "AD"],
  "legal_moves": ["AS", "2S"],
  "solver_top_3": [
    {"move": "AS", "win_prob": 0.684, "ev": 1.42},
    {"move": "2S", "win_prob": 0.512, "ev": 0.85}
  ]
}
```

### C. `ClaudeAdvice` (Structured Output from Claude)
```json
{
  "recommended_move": "AS",
  "reason": "Wins the trick immediately and strips opponents' remaining spades while preserving KH.",
  "risk_warning": "If Seat 2 is void in spades, they may trump; safe here since trumps are not active."
}
```

---

## 5. Module-by-Module Implementation Blueprint

### Phase 1: Wireless Capture & Watchdog (`src/capture/`)
* **`adb_watchdog.py`**: Background task pinging `adb get-state` every 2 seconds. If disconnected or frame stream stalls for >2.0s, automatically executes `adb connect <PHONE_IP>:<ADB_PORT>` and restarts the `scrcpy` stream subprocess.
* **`stream_reader.py`**: Reads decoded frames from `scrcpy` (via `PyAV` / raw H.264 pipe or `scrcpy-client`) into a single-slot ring buffer (always dropping stale frames so Vision only ever processes the newest frame).

### Phase 2: Perception & Vision Fallback (`src/vision/`)
* **`config/rois.json`**: Store normalized `[x1, y1, x2, y2]` bounding boxes (0.0 to 1.0) so coordinate crops remain valid regardless of stream resolution scaling.
* **`detector.py`**:
  1. Compute pixel-difference on cropped board regions; skip inference if the frame is static.
  2. Run OpenCV multi-scale template matching (`cv2.matchTemplate`) on card rank/suit corners (<15ms).
  3. Return `ObservedState` along with the lowest single-card match score as `confidence`.
* **`claude_vision.py`**: Triggered **only** if `confidence < 0.80` persists for >1.5 seconds (e.g., bonus modal, network popup, unrecognized card layout). Encodes the cropped game board as a 75%-quality JPEG and asks Claude Vision to return the `ObservedState` JSON schema. Log the image locally for future template extraction.

### Phase 3: State Reconciler & Belief Engine (`src/engine/`)
* **`reconciler.py`**:
  * **Animation Debounce**: Wait until **2 consecutive frames (~150ms apart)** produce the exact same `ObservedState` before accepting it.
  * **JSON Hash Gate**: Compute `sha256(canonical_json(state))`. If identical to the last confirmed state, discard immediately.
  * **Event Diff**: Compare `prev_state` vs. `curr_state` to emit clean events (`CARD_PLAYED`, `NEW_HAND_DEALT`, `TURN_CHANGED`).
* **`belief_state.py` & `rules.py`**:
  * Maintain `known_cards = my_hand | table_cards | discard_history`.
  * Compute `unseen_pool = full_deck - known_cards`.
  * If Vision detects an impossible state transition (e.g., missed trick due to Wi-Fi spike), perform a **Hard State Snap** directly from the new `ObservedState` without crashing.

### Phase 4: Two-Tier Advisor (`src/solver/` & `src/advisor/`)
* **`ismcts.py` (Tier 1 — Instant)**:
  * Sample `N` random deals of `unseen_pool` across opponent hands consistent with known voids/constraints.
  * Run MCTS / Expectimax rollouts for ~40ms and return `solver_top_3`.
* **`claude_brain.py` (Tier 2 — Async)**:
  * Skip Claude API call if `len(legal_moves) == 1` or top solver move has `win_prob >= 0.95` (saves latency and API cost).
  * Otherwise, send `AdvisorPayload` to `claude-sonnet-4-6` using Structured Outputs.
  * **Strict Validation**: Verify `response.recommended_move in legal_moves`. If invalid, fall back to `solver_top_3[0]["move"]` and flag a warning.

### Phase 5: Duplicate UI & WebSockets (`src/server/`)
* **`ws_manager.py` + `index.html`**:
  * **WebSocket Push #1 (~100ms after turn starts)**: Renders the mirrored duplicate board, unseen card counter, and highlights `solver_top_3[0]` in green with win %.
  * **WebSocket Push #2 (~900ms after turn starts)**: Populates the **Claude Strategy Box** with `reason` and any `risk_warning` badge.
