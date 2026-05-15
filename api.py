"""
Browser Research Agent — FastAPI Endpunkt
Ermöglicht Aufruf aus n8n, anderen Agenten oder beliebigen HTTP-Clients.

Endpunkte:
  GET  /health          → Status-Check
  GET  /docs            → Swagger UI (automatisch)
  POST /research        → Synchrone Recherche (blockiert bis fertig)
  POST /research/async  → Async mit Task-ID (für lange Anfragen)
  GET  /task/{task_id}  → Status eines async Tasks

n8n Integration:
  HTTP Request Node → POST http://localhost:8504/research
  Body: {"query": "deine Suchanfrage"}
  Response: strukturiertes JSON direkt verwendbar
"""

import asyncio
import uuid
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from agent import run_agent


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Browser Research Agent API",
    description="LangGraph + Playwright + Pydantic — lokale KI-Webrecherche, DSGVO-konform",
    version="2.0.0",
)

# CORS — erlaubt Aufrufe aus Browser, n8n, anderen Services
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Task-Speicher für async Requests (in-memory, für Produktion: Redis)
tasks: dict = {}


# ── Request/Response Schemas ──────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query: str = Field(..., description="Suchanfrage auf Deutsch oder Englisch",
                       example="Data Scientist Jobs Berlin remote 2025")

class ResearchResponse(BaseModel):
    success: bool
    query: str
    optimierte_suchanfrage: str = ""
    zusammenfassung: str = ""
    kernpunkte: list[str] = []
    quellen: list[str] = []
    confidence: str = ""
    status_log: list[str] = []
    error: Optional[str] = None
    duration_seconds: Optional[float] = None

class AsyncTaskResponse(BaseModel):
    task_id: str
    status: str  # pending | running | done | error
    created_at: str
    result: Optional[ResearchResponse] = None


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────

def agent_result_to_response(result: dict, query: str, duration: float) -> ResearchResponse:
    """Wandelt AgentState in ResearchResponse um."""
    if result.get("report"):
        r = result["report"]
        return ResearchResponse(
            success=True,
            query=query,
            optimierte_suchanfrage=r.get("optimierte_suchanfrage", ""),
            zusammenfassung=r.get("zusammenfassung", ""),
            kernpunkte=r.get("kernpunkte", []),
            quellen=r.get("quellen", []),
            confidence=r.get("confidence", ""),
            status_log=result.get("status_log", []),
            duration_seconds=round(duration, 1),
        )
    return ResearchResponse(
        success=False,
        query=query,
        error=result.get("error", "Unbekannter Fehler"),
        status_log=result.get("status_log", []),
        duration_seconds=round(duration, 1),
    )


def run_task(task_id: str, query: str):
    """Wird im Hintergrund ausgeführt für async Tasks."""
    tasks[task_id]["status"] = "running"
    start = datetime.now()
    try:
        result = run_agent(query)
        duration = (datetime.now() - start).total_seconds()
        tasks[task_id]["status"] = "done"
        tasks[task_id]["result"] = agent_result_to_response(result, query, duration)
    except Exception as e:
        tasks[task_id]["status"] = "error"
        tasks[task_id]["result"] = ResearchResponse(
            success=False, query=query, error=str(e))


# ── Endpunkte ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """Status-Check — von n8n oder Monitoring aufrufbar."""
    return {
        "status": "ok",
        "agent": "Browser Research Agent v2",
        "nodes": ["optimize_query", "search_and_select", "fetch_pages", "synthesize"],
        "features": ["playwright", "duckduckgo", "pydantic", "langgraph"],
    }


@app.post("/research", response_model=ResearchResponse, tags=["Recherche"])
async def research(request: ResearchRequest):
    """
    Synchrone Recherche — blockiert bis der Agent fertig ist (~1-3 Min).

    **n8n Verwendung:**
    - HTTP Request Node → POST http://localhost:8504/research
    - Body (JSON): {"query": "deine Suchanfrage"}
    - Timeout in n8n auf 180000ms setzen

    **Rückgabe:** Strukturiertes JSON mit Zusammenfassung, Kernpunkten, Quellen.
    """
    start = datetime.now()
    # Playwright ist synchron → in Thread auslagern damit FastAPI nicht blockiert
    result = await asyncio.to_thread(run_agent, request.query)
    duration = (datetime.now() - start).total_seconds()
    return agent_result_to_response(result, request.query, duration)


@app.post("/research/async", response_model=AsyncTaskResponse, tags=["Recherche"])
async def research_async(request: ResearchRequest, background_tasks: BackgroundTasks):
    """
    Asynchrone Recherche — gibt sofort eine Task-ID zurück.
    Status mit GET /task/{task_id} abfragen.

    **n8n Verwendung (Webhook-Modus):**
    1. POST /research/async → erhalte task_id
    2. Warte 90 Sekunden (Wait-Node)
    3. GET /task/{task_id} → hole Ergebnis
    """
    task_id = str(uuid.uuid4())[:8]
    tasks[task_id] = {
        "task_id": task_id,
        "status": "pending",
        "created_at": datetime.now().isoformat(),
        "result": None,
    }
    background_tasks.add_task(run_task, task_id, request.query)
    return AsyncTaskResponse(**tasks[task_id])


@app.get("/task/{task_id}", response_model=AsyncTaskResponse, tags=["Recherche"])
def get_task(task_id: str):
    """Status und Ergebnis eines async Tasks abrufen."""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' nicht gefunden")
    t = tasks[task_id]
    return AsyncTaskResponse(
        task_id=t["task_id"],
        status=t["status"],
        created_at=t["created_at"],
        result=t["result"],
    )


@app.get("/tasks", tags=["System"])
def list_tasks():
    """Alle Tasks auflisten (für Debugging)."""
    return [{"task_id": k, "status": v["status"], "created_at": v["created_at"]}
            for k, v in tasks.items()]


# ── Start ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8504, reload=False)
