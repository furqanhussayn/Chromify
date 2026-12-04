# CHROMIFY Playground Frontend

The React + TypeScript + Vite frontend provides the editorial CHROMIFY
Playground interface.

## Install

```powershell
cd frontend
npm install
```

## Environment

Copy `.env.example` to `.env` if needed:

```text
VITE_API_BASE_URL=http://127.0.0.1:8000
```

## Run

Start the backend from the repository root:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend:

```powershell
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173/`.

## Checks

```powershell
npm run build
npm run lint
```
