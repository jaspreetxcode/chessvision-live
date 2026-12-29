# ChessVision Live

**ChessVision Live** turns any physical chessboard at home into a live-streamed, AI-analyzed digital match.

## Features

- **Live Physical-Board Stream**: Point your webcam or phone camera at your board, calibrate the 4 board corners once, and play naturally. OpenCV homography warping and legal-move-constrained vision tracking detect moves, reject hand occlusions, compensate for lighting shifts and minor camera shake, and log every move live.
- **Full Match Log & PGN**: Persists every match in SQLite with SAN, UCI, FEN snapshots, and downloadable PGN exports.
- **Chess.com-Style AI Insights & Strategy Naming**: Evaluates every move using Stockfish (when available) or the built-in alpha-beta engine, identifies the opening (ECO + name), classifies moves (`Best`, `Excellent`, `Good`, `Inaccuracy`, `Mistake`, `Blunder`), tags tactical/strategic motifs (`Fork`, `Pin / Skewer`, `Hanging Piece`, `King Safety / Castling`, `Center Control`, `Endgame Technique`), and explains what a better move would achieve.
- **Player Stats & Targeted Puzzles**: Tracks accuracy by game phase (`Opening`, `Middlegame`, `Endgame`), surfaces top weakness themes, and prioritizes interactive puzzles targeting those gaps.
- **Built-in Demo Simulator**: Test the full OpenCV tracking pipeline immediately without a physical board via **Simulate Next Move** or **Auto-Play Demo**.

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI routes, WebSocket live stream, and camera control
│   ├── vision.py        # OpenCV perspective warping, occlusion rejection, move detection
│   ├── analyzer.py      # Opening book, Stockfish/alpha-beta evaluation, coaching insights, PGN
│   ├── models.py        # Pydantic schemas and SQLite persistence (MatchStore)
│   ├── puzzles.py       # Curated tactical puzzle bank and weakness-based recommendations
│   └── static/          # Single-page web UI (HTML, CSS, vanilla JS)
├── tests/
│   ├── test_analyzer_and_puzzles.py
│   ├── test_api.py
│   └── test_vision.py
├── .github/workflows/ci.yml
├── .env.example
├── .gitattributes
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Prerequisites

- Python **3.12+**
- *(Optional)* [Stockfish](https://stockfishchess.org/) for grandmaster-strength move evaluation

## Installation

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
# Or, for development and running tests:
pip install -r requirements-dev.txt
```

## Quick Start

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open **[http://localhost:8000](http://localhost:8000)** in Chrome or Safari.

> **Important:** Use `localhost`, not `0.0.0.0`, because browsers block `getUserMedia` camera access on `http://0.0.0.0`.

### Streaming from a Phone Browser on Wi-Fi

Mobile browsers require HTTPS for `getUserMedia` on non-localhost IPs. You can either:

1. Generate a local self-signed certificate and run `uvicorn` with SSL:
   ```bash
   openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 365 -nodes -subj "/CN=localhost"
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile key.pem --ssl-certfile cert.pem
   ```
   Then open `https://<your-computer-ip>:8000` on your phone.
2. Or click **Use Mac/USB/IP Cam** in the UI and enter camera index `0` (webcam/Continuity Camera) or an IP camera stream URL.

### Try Immediately Without a Physical Board

Click **Simulate Next Move** or **Auto-Play Demo** in the **Live Stream** tab to watch the real OpenCV tracker detect moves on a perspective-warped synthetic camera feed.

## Configuration

See [.env.example](.env.example) for supported environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `CHESSVISION_DB_PATH` | `data/chessvision.db` | Path to the SQLite database file |
| `STOCKFISH_PATH` | Auto-detected from `PATH` | Path to a Stockfish binary; falls back to the built-in alpha-beta engine if unset |

## API Overview

| Method & Path | Description |
| --- | --- |
| `GET /api/health` | Health check and active analysis engine |
| `GET /api/matches` | List saved matches |
| `POST /api/matches` | Create a new match |
| `GET /api/matches/{match_id}` | Retrieve match details, move log, and PGN |
| `DELETE /api/matches/{match_id}` | Delete a match |
| `POST /api/matches/{match_id}/calibrate` | Set 4-corner board calibration, orientation, and sensitivity |
| `POST /api/matches/{match_id}/reset-reference` | Reset the baseline board snapshot |
| `POST /api/matches/{match_id}/frame` | Submit a single camera frame (base64 JPEG) |
| `POST /api/matches/{match_id}/move` | Submit a manual move (SAN or UCI) |
| `POST /api/matches/{match_id}/undo` | Undo the last move |
| `POST /api/matches/{match_id}/finish` | Mark a match completed with result |
| `POST /api/matches/{match_id}/demo-step` | Run a simulated camera move or hand occlusion step |
| `POST /api/matches/{match_id}/local-camera/{start\|tick\|stop}` | Manage a server-side USB/IP camera feed |
| `GET /api/stats` | Aggregated accuracy, openings, phase stats, and weakness themes |
| `GET /api/puzzles` | List puzzles prioritized by player weaknesses |
| `POST /api/puzzles/attempt` | Record a puzzle attempt |
| `WS /ws/matches/{match_id}` | Real-time bidirectional camera stream and vision updates |

## Running Tests

```bash
pytest -v
```

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup and guidelines.

## License

Licensed under the [MIT License](LICENSE).
