# RIFT 2026 - Money Muling Detection Engine

Web-based graph forensics application for detecting money muling rings from transaction CSV files.

## Live Demo URL
- Add your deployed URL here after deployment.

## Tech Stack
- Backend: Python, FastAPI, Pandas, NetworkX
- Frontend: React, Cytoscape.js, Vite
- Deploy: Render (backend) + Vercel (frontend)

## System Architecture
- CSV upload from frontend to FastAPI backend.
- Backend parses and validates required schema.
- Directed transaction graph is built (`sender_id -> receiver_id`).
- Pattern detectors identify rings:
  - cycle (length 3-5)
  - fan_in/fan_out with 72-hour window
  - shell_chain with intermediate low-activity accounts
- Risk scoring generates suspicious account ranking.
- Frontend renders full interactive graph + ring highlights + downloadable JSON.

## Required CSV Input Schema (Exact)
Columns must be exactly:
- `transaction_id`
- `sender_id`
- `receiver_id`
- `amount`
- `timestamp` in format `YYYY-MM-DD HH:MM:SS`

Optional columns for real evaluation metrics in UI/PDF:
- account-level: `account_id` + one of `label`, `is_mule`, `is_fraud`, `ground_truth`, `actual_label`, `fraud_label`, `mule_label`
- transaction-side account labels: `sender_label` / `receiver_label` (or `sender_is_mule`, `receiver_is_mule`, etc. with the same suffix set above)

Accepted positive values: `1`, `true`, `yes`, `fraud`, `mule`, `suspicious`  
Accepted negative values: `0`, `false`, `no`, `legit`, `normal`

## Exact JSON Output Format (`POST /analyze`)
```json
{
  "suspicious_accounts": [
    {
      "account_id": "ACC_00123",
      "suspicion_score": 87.5,
      "detected_patterns": ["cycle_length_3", "fan_in_72h"],
      "ring_id": "RING_001"
    }
  ],
  "fraud_rings": [
    {
      "ring_id": "RING_001",
      "member_accounts": ["ACC_00123", "ACC_00456"],
      "pattern_type": "cycle",
      "risk_score": 95.3
    }
  ],
  "summary": {
    "total_accounts_analyzed": 500,
    "suspicious_accounts_flagged": 15,
    "fraud_rings_detected": 4,
    "processing_time_seconds": 2.3
  }
}
```

## Suspicion Score Methodology
- Base score from highest-risk ring membership.
- Fraud Evidence Score (FES) from ring + temporal coherence evidence:
  - cycle (3-5), fan-in/out in 72h, shell-chain patterns
  - burstiness, pass-through latency, cycle tightness, amount structuring
- Legitimacy Likelihood Score (LLS):
  - merchant-like signature
  - payroll-like signature
- Centrality amplification:
  - PageRank contribution
  - Betweenness centrality contribution
- Multi-pattern bonus for accounts involved in multiple detected behaviors.
- LLS reduces final suspicion score to limit false positives.
- Final score clipped to `0-100` and sorted descending.

## Pattern Detection Logic
- `cycle`: `simple_cycles` detection for cycle length 3-5.
- `fan_in`: >= threshold unique senders to one receiver within a 72-hour rolling window.
- `fan_out`: >= threshold unique receivers from one sender within a 72-hour rolling window.
- `shell_chain`: paths with >=3 hops where intermediate accounts have 2-3 total transactions.

## False Positive Controls
- Fan-in exclusion heuristics for likely merchant-like sink accounts.
- Fan-out exclusion heuristics for likely payroll-like distributor accounts.

## Complexity Analysis
- Graph build: `O(T)` where `T` is number of transactions.
- Fan window scans: `O(T)` per grouping pass (two-pointer rolling window).
- Cycle detection: graph-dependent; bounded by cycle length filter (3-5).
- Shell-chain DFS: bounded by max hop depth (`shell_max_hops`).
- Practical target: <=30 seconds for ~10K transactions.

## API Endpoints
- `GET /health`
- `POST /analyze`: returns exact required JSON contract.
- `POST /analyze-detailed`: returns exact output + visualization payload for UI.

## Local Setup
### Backend
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Usage
1. Open homepage.
2. Upload CSV with exact schema.
3. Click `Run Detection`.
4. Review:
- Interactive directed graph
- Fraud Ring Summary Table
- Suspicious Accounts Table
5. Click `Download JSON Output`.

## Deployment
### Render (Backend)
- Root: `backend`
- Build: `pip install -r requirements.txt`
- Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

### Vercel (Frontend)
- Root: `frontend`
- Build: `npm run build`
- Output: `dist`
- Env: `VITE_API_BASE=https://<backend-url>`

## Docker Setup (Assignment)
This project backend is implemented with FastAPI (Python API), containerized the same way as a Flask-style API service.

### Files Added
- `backend/Dockerfile`
- `frontend/Dockerfile`
- `docker-compose.yml`
- `backend/.dockerignore`
- `frontend/.dockerignore`

### Build and Run with Docker Compose
```bash
docker compose build
docker compose up -d
docker compose ps
```

Access:
- Frontend: `http://localhost:5173`
- Backend health: `http://localhost:8000/health`

### Stop Containers
```bash
docker compose down
```

### Tag and Push to Docker Hub
Replace `yourusername` with your Docker Hub username.
```bash
docker build -t frontend-local:v1 ./frontend
docker build -t backend-local:v1 ./backend
docker tag frontend-local:v1 yourusername/frontend:v1
docker tag backend-local:v1 yourusername/backend:v1
docker push yourusername/frontend:v1
docker push yourusername/backend:v1
```

### Pull and Run on Another Machine
```bash
docker pull yourusername/frontend:v1
docker pull yourusername/backend:v1
docker compose up -d
```

## Known Limitations
- Heuristic false-positive controls are rule-based, not ML-trained.
- Very dense graphs can increase runtime for cycle/path enumeration.
- Ring merging across overlapping patterns can be tuned further for specific datasets.

## Team Members
- Add names here.

## Repository Hygiene
- Keep repo public.
- Include `.gitignore` (exclude `node_modules`, virtualenvs, env files).
- Do not commit secrets.
