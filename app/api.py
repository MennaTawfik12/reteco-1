import os, time
from html import escape
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from search import search, texts, set_model, stats
import search as S

app = FastAPI()
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "dev")

@app.get("/health")            # liveness: process is up
def health():
    return {"status": "ok"}

@app.get("/ready")             # readiness: data + model loaded
def ready():
    return {"status": "ready", "docs": len(texts), "model_enabled": S.model_enabled}

@app.get("/search")            # JSON endpoint for load testing
def api_search(q: str, k: int = 10):
    t = time.time()
    used, results = search(q, k)
    return {"answered_by": used,
            "ms": round((time.time() - t) * 1000),
            "results": [{"id": d, "score": s} for d, s in results]}

@app.post("/admin/model")      # failure test switch
def toggle(state: str, token: str):
    if token != ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="forbidden")
    set_model(state == "on")
    return {"model_enabled": S.model_enabled}

@app.get("/metrics")
def metrics():
    return {**stats, "model_enabled": S.model_enabled}

@app.get("/", response_class=HTMLResponse)
def home(q: str = ""):
    page = f"""<meta charset="utf-8"><h2>Economics search</h2>
    <form><input name="q" size="60" value="{escape(q)}"> <button>Search</button></form>"""
    if q.strip():
        used, results = search(q)
        page += f"<p>Answered by: {used}</p><ol>"
        page += "".join(f"<li>{escape(texts[d][:200])}</li>" for d, _ in results)
        page += "</ol>"
    return page