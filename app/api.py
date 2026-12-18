import os, time
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from search import search, texts, set_model, stats
import search as S

app = FastAPI()
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "dev")

def preview(t, n):
    if n <= 0 or len(t) <= n:
        return t if n > 0 else ""
    return t[:n].rsplit(" ", 1)[0] + "…"   # cut at a word boundary

@app.get("/health")            # liveness: process is up
def health():
    return {"status": "ok"}

@app.get("/ready")             # readiness: data + model loaded
def ready():
    return {"status": "ready", "docs": len(texts), "model_enabled": S.model_enabled}

@app.get("/search")            # JSON endpoint for the page and for load testing
def api_search(q: str, k: int = 10, chars: int = 1500):
    t = time.time()
    used, results = search(q, k)
    return {"answered_by": used,
            "ms": round((time.time() - t) * 1000),
            "results": [{"id": d, "score": s, "text": preview(texts[d], chars)} for d, s in results]}

@app.post("/admin/model")      # failure test switch
def toggle(state: str, token: str):
    if token != ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="forbidden")
    set_model(state == "on")
    return {"model_enabled": S.model_enabled}

@app.get("/metrics")
def metrics():
    return {**stats, "model_enabled": S.model_enabled}

@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))