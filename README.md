#  Cloud Deployment and Startup System Design

This branch is (built on `task1a-bm25-experiments`).


## What it is
A hypothetical startup, serving economics passage search.
The RETECO retrieval model (BGE-small dense retriever, chunked) is one
component. BM25 is the fallback when the model is down, busy or slow.

## Layout
- `app/`      build_index.py, search.py (model + fallback + cache), api.py (FastAPI)
- `loadtest/` Locust scripts, step/failure test scripts, raw CSV data, HTML reports, plots
- `deploy/`   Dockerfile and cloud deployment files (coming)
- `docs/`     architecture diagram, design document, business plan (coming)

## Run locally (from the repo root)
```bash
python -m venv .venv312 && source .venv312/Scripts/activate
pip install fastapi uvicorn sentence-transformers numpy locust pandas matplotlib
python app/build_index.py                      # once, ~15 min
uvicorn api:app --app-dir app --port 8000
```
Endpoints: `/health`, `/ready`, `/search?q=...`, `/metrics`,
`POST /admin/model?state=on|off&token=...` (failure test switch).

Useful settings (environment variables): `CACHE_SIZE`, `MODEL_SLOTS`,
`SLOT_WAIT`, `DENSE_TIMEOUT`, `TORCH_THREADS`, `MODEL_OFF`, `ADMIN_TOKEN`.

## Load tests
```bash
CACHE_SIZE=0 uvicorn api:app --app-dir app --port 8000   # cache off = honest capacity
python loadtest/make_queries.py                          # dev queries -> loadtest/queries.txt
bash loadtest/step_test.sh http://127.0.0.1:8000 run1 "5 10 20 40"
bash loadtest/failure_test.sh http://127.0.0.1:8000 failure 5
```

## Results so far (local rehearsal, single instance)
| Users | p95 | Fallback rate |
|---|---|---|
| 5  | 830 ms  | 0.5% |
| 10 | 1100 ms | 6.9% |

Failure test (model switched off for 60 s): 0 failed requests of 625;
fallback served all answers during the outage. Cloud results: TBD.

## Not committed
`index/` (embeddings, ~200 MB) and `.venv312/`. The index is rebuilt with
`app/build_index.py`. The dataset comes from `reteco_data/`.
