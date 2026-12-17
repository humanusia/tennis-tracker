# CourtVision Studio — AI Tennis Tracker & Multi-POV Video Editor

Full-stack, API-first tennis video analysis and **Multi-POV broadcast video editor** inspired by SwingVision (clean-room architectural reconstruction) and extended with synchronized **Top-View Court POV**, **Side-View Elevation POV**, **Shot Type Classification**, **Ball Speed (`km/h`)**, **Manual Overrides**, and **H.264 MP4 Export**.

## Key Features

- **Court Calibration (Homography + 3D PnP):** Auto-detects the 4 outer doubles corners or lets you drag handles directly on the frame to solve 3D camera pose and focal length.
- **Ball Tracking & 3D Ray-Gravity Solver:** Combines temporal differencing + optic-yellow HSV detection with a 3D ballistic least-squares solver (`g = 9.81 m/s²`) to estimate speed in **km/h**, peak arc height, net clearance, bounce coordinates, and **In/Out** calls.
- **Shot Classification & Rally Auto-Trim:** Tags `Serve`, `Forehand`, `Backhand`, `Volley`, `Overhead`, and `Slice`, and segments active rallies from dead time.
- **Multi-POV Video Editor (5 Layouts):** Switch live or export in **3-Panel Broadcast**, **PiP Overlay**, **Split Analytical**, **Dual Tactical (2D/3D)**, or **9:16 Social Reel**, with custom trim, Auto-Trim Rallies, slow-motion (`0.5x`), and manual shot/ball-pin overrides.

---

## Quickstart (Windows PowerShell)

### 1. Start the FastAPI Backend (`:8000`)

```powershell
cd d:\Gemini\projects\tennis\backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the Next.js Studio Frontend (`:3000`)

```powershell
cd d:\Gemini\projects\tennis\web
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) and click **Generate Demo Match & Open Editor** (or upload your own tennis MP4/MOV/WebM).

---

## Automated Verification

```powershell
# Backend CV, 3D Physics, API & MP4 Export Tests
d:\Gemini\projects\tennis\backend\.venv\Scripts\pytest.exe d:\Gemini\projects\tennis\backend\tests -v

# Frontend TypeScript & Production Build
cd d:\Gemini\projects\tennis\web; npm run build
```

---

## Architecture & Mobile Expansion

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [packages/shared-schema/types.ts](packages/shared-schema/types.ts) for the API-first contract ready for future Flutter / React Native / iOS Swift clients.
