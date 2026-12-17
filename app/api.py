from html import escape
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from search import search, texts

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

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