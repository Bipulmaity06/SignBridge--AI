# SignPulse AI — Web Interface

Animated, browser-based frontend (`web/`) and FastAPI inference backend (`web_api/`) for the ASL Letters (`A`–`Z`) and Digits (`0`–`9`) recognition project.

## Features

- **Privacy-First Architecture**: MediaPipe Tasks Vision (`HandLandmarker`) runs locally in your browser via WebAssembly/WebGL. Only 3D hand landmark coordinates (not video frames) are sent to `POST /predict` (~15 RPS throttled).
- **Read-Only Reuse of Trained Artifacts**: Loads `models/best_model.keras`, `models/scaler.joblib`, `models/labels.json`, and `src/utils.normalize()` without modifying any existing project files.
- **Live Recognition Studio**: Real-time hand skeleton overlay, circular confidence & 1.5s hold rings, 10-frame majority smoothing, Top-3 bars, confidence threshold slider, and Word Builder (`Space`, `Backspace`, `Clear`, `Speak`, `Copy`).
- **Sign Library**: Searchable & filterable 36-card flip grid with copied reference images and hand-shape descriptions.
- **Gamified Practice Mode**: Letters/Digits/Mixed challenges, 60s countdown timer, confetti celebrations, and `localStorage` best-streak persistence.

## Setup & Run

1. Install web dependencies into the existing `.venv`:
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements-web.txt
   ```

2. Start the FastAPI server (serves both the API and `web/` static site):
   ```powershell
   .venv\Scripts\python.exe web_api/server.py
   ```

3. Open in your browser:
   ```text
   http://localhost:8000
   ```

## Tests

Run the backend API tests:
```powershell
.venv\Scripts\python.exe -m pytest tests_web -v
```
