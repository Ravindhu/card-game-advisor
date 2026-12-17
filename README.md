# Wireless Android + Laptop Card Game Advisor & Duplicate UI

A real-time, two-device card game assistant that mirrors an untethered **Android Play Device (Device A)** onto a **Laptop Host (Device B)** over 5GHz Wi-Fi. The laptop runs a local OpenCV card detector, a belief-state rules engine, and an Information-Set MCTS solver for sub-150ms move recommendations, paired with gated **Claude API** calls for strategic reasoning and rare visual fallback.

---

## Architecture Overview

```text
[Android Phone (5GHz Wi-Fi)]
       │  Wireless ADB + scrcpy (H.264, 1080p max, 15 FPS)
       ▼
[Laptop Worker & FastAPI Server]
  ├── StreamReader + AdbWatchdog   ──► Single-slot RAM frame buffer + auto-reconnect
  ├── CardDetector (OpenCV)        ──► Multi-scale corner template match (<20ms)
  │     └─► Low confidence (<0.80) ──► ClaudeVision fallback (75% JPEG)
  ├── StateReconciler              ──► 2-frame animation debounce + SHA-256 hash diff
  ├── BeliefState + RuleSet        ──► Known cards, unseen pool, suit voids, legal moves
  └── Two-Tier Advisor
        ├── Tier 1: ISMCTSSolver   ──► Instant top 3 moves + win % (<50ms)
        └── Tier 2: ClaudeBrain    ──► Gated strategic explanation & risk alerts (~800ms)
       │
       ▼  WebSockets (/ws)
[Duplicate Advisor Web UI — http://127.0.0.1:8000]
```

---

## Prerequisites

1. **Python 3.11+** installed on your laptop.
2. **Android Platform Tools (`adb`)** and **`scrcpy` (v2.0+)** installed and added to your system `PATH`.
3. **Android Phone (Device A):**
   - Enable **Developer Options** → turn on **Stay awake** and **Wireless debugging**.
   - Connect both your phone and laptop to the **same 5GHz Wi-Fi network** (or use your laptop's Wi-Fi hotspot).
4. **Anthropic API Key** for `claude-sonnet-4-6`.

---

## Installation & Setup

### 1. Clone the Repository & Install Dependencies
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd card-game-advisor

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your values:
```bash
cp .env.example .env
```

Edit `.env`:
```env
ANTHROPIC_API_KEY=sk-ant-your-key-here
PHONE_IP=192.168.1.50
ADB_PORT=5555
GAME_TYPE=callbreak
MY_SEAT=0
SOLVER_BUDGET_MS=45
DASHBOARD_HOST=127.0.0.1
DASHBOARD_PORT=8000
LOG_LEVEL=INFO
```

### 3. Pair & Connect Wireless ADB
On your Android phone, open **Settings → Developer options → Wireless debugging**:
```bash
# One-time pairing (use the pairing IP:port and 6-digit code shown on phone):
adb pair <PHONE_IP>:<PAIRING_PORT>

# Connect for streaming (use the main IP:port shown on Wireless debugging screen):
adb connect <PHONE_IP>:<ADB_PORT>
```

---

## Running the Advisor

### Mode 1: Demo Mode (Test Dashboard Without Phone)
Verify the WebSocket server and Duplicate Board UI immediately using sample game states:
```bash
python -m src.main --demo
```
Open **`http://127.0.0.1:8000`** in your browser.

---

### Mode 2: Calibrate Screen Regions & Card Templates (Before Live Play)
1. Open a match on your Android phone so cards are visible in your hand.
2. Grab a live frame and generate a visual bounding-box preview:
   ```bash
   python tools/calibrate.py --grab
   ```
3. Open `logs/calibration_preview.png` and verify that the white corner boxes align with the rank and suit of your cards. If needed, adjust the normalized `[x1, y1, x2, y2]` coordinates in `config/rois.json` and re-run `--grab`.
4. Slice out your card corner templates (list the cards in your hand from left to right):
   ```bash
   python tools/calibrate.py --slice-hand AS KH 10D 7C 2S
   ```
   *(Repeat across a few hands until all 52 card templates are saved in `config/templates/`.)*

---

### Mode 3: Live Wireless Play
Once your templates are calibrated and your phone is connected via Wireless ADB:
```bash
python -m src.main
```
Open **`http://127.0.0.1:8000`** on your laptop to view the live mirrored board, instant solver probabilities, Claude strategy explanations, and manual card override controls.

---
## One-Command Quick Start

### Windows (PowerShell)
```powershell
git clone https://github.com; cd card-game-advisor; python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; Copy-Item .env.example .env; Set-Content .gitignore ".env`n.venv/`n__pycache__/`n*.py[cod]`nlogs/"; python -m src.main --demo
```

### macOS / Linux (Bash / Zsh)
```bash
git clone https://github.com && cd card-game-advisor && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && cp .env.example .env && printf ".env\n.venv/\n__pycache__/\n*.py[cod]\nlogs/\n" > .gitignore && python -m src.main --demo
```

---

## One-Command Wireless Calibration (After Editing `.env`)

Once you add your `ANTHROPIC_API_KEY`, `PHONE_IP`, and `ADB_PORT` to `.env`, connect your Android phone over 5GHz Wi-Fi and grab a calibration frame in one line:

### Windows (PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1; adb connect "\(((Get-Content .env \vert{} Select-String '^PHONE_IP=').ToString().Split('=')[1]):\)((Get-Content .env | Select-String '^ADB_PORT=').ToString().Split('=')[1])"; python tools/calibrate.py --grab
```

### macOS / Linux (Bash / Zsh)
```bash
source .venv/bin/activate && set -a && source .env && set +a && adb connect "\(PHONE_IP:\)ADB_PORT" && python tools/calibrate.py --grab
```

## Adding New Card Games

This project uses a pluggable `RuleSet` interface (`src/engine/base_rules.py`):
1. Create a new file under `src/engine/games/<your_game>.py` subclassing `RuleSet`.
2. Register it in `src/engine/games/__init__.py`.
3. Set `GAME_TYPE=<your_game>` in `.env`.

