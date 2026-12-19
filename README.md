# AskBase: RETECO cloud deployment bonus

AskBase is a prototype for searching Economics passages. It reuses the
chunked BGE-small retriever from RETECO Track 1a. When dense search is
disabled for requests, busy, or times out, the app can answer using tuned
BM25. The interface shows which retriever answered and the time reported
by the app.

This branch is based on `task1a-bm25-experiments`. The local Docker build,
BGE search, and BM25 fallback have been demonstrated. Cloud Run deployment
and cloud load testing are pending.

## Repository layout

| Path | Purpose |
|---|---|
| `app/api.py` | FastAPI endpoints and the AskBase web interface |
| `app/search.py` | BGE search, BM25 fallback, caching, and model concurrency limits |
| `app/build_index.py` | Builds the Economics embedding index |
| `app/static/` | AskBase frontend |
| `Dockerfile` | Builds the CPU inference container |
| `requirements-docker.txt` | Pinned dependencies for the container build |
| `.dockerignore` | Excludes local files from the Docker build context |
| `loadtest/` | Locust scripts, raw results, and local failure-test evidence |

## Run locally with Docker

Run these commands from the repository root on the machine that has the
Economics corpus and index:

```bash
ls reteco_data/track1_tempo/economics/documents.jsonl \
   index/economics/embeddings.npy \
   index/economics/chunk_docs.npy \
   index/economics/doc_ids.json
```

If the corpus is present and the index is missing, activate the project
environment and build the index once:

```bash
python app/build_index.py
```

The Docker build copies the Economics corpus and index from the local
build context. A fresh clone needs those files before building.

```bash
docker build -t reteco-app .
docker run --rm -p 127.0.0.1:8000:8000 reteco-app
```

Open `http://localhost:8000` and search for an Economics question. In a
second terminal, you can check the API directly:

```bash
curl -fsS http://localhost:8000/health
curl -fsS -G --data-urlencode "q=What causes inflation in an economy?" \
  http://localhost:8000/search
```

The search response identifies the retriever in `answered_by`. The API
also exposes `/ready` and `/metrics`.

## Demonstrate the BM25 fallback

Start a second container with BGE disabled for requests:

```bash
docker run --rm -e MODEL_OFF=1 \
  -p 127.0.0.1:8001:8000 reteco-app
```

Open `http://localhost:8001` and submit the same query. The interface
should show **Backup: BM25**.

In the recorded local demo, the inflation query returned results in
**533 ms with BGE-small** and **98 ms with BM25**. These are individual
response times displayed by the app. The current container still loads
the BGE weights during startup in `MODEL_OFF` mode. Starting the service
when those weights fail to load is a separate test.

## Local load and failure tests

With Locust installed in the project environment, generate the query
list and run the stepped test against the local service:

```bash
python loadtest/make_queries.py
bash loadtest/step_test.sh http://127.0.0.1:8000 run1 "5 10 20 40"
```

The following results come from the recorded local single-instance
rehearsal.

| Concurrent users | p95 response time | Fallback rate |
|---:|---:|---:|
| 5 | 830 ms | 0.5% |
| 10 | 1,100 ms | 6.9% |

In a separate 180-second failure rehearsal, the model was switched off
for 60 seconds. Locust recorded **625 requests and zero failures**
across the full test. BM25 served the requests during the model-off
interval. The [raw test artifacts](loadtest/) are in the repository.

The existing admin switch is for the local demo. Secure or disable it
before exposing the service publicly. Report HTTP errors and successful
BM25 fallbacks separately when measuring cloud capacity.

## Cloud Run deployment plan

1. Verify that BM25 starts independently when BGE fails to load.
2. Deploy a private Cloud Run revision and set its container port to
   `8000`, matching the current Dockerfile.
3. Check `/health` and `/search` on the deployed service. Repeat the
   model-off demo and confirm that BM25 still returns results.
4. Run stepped Locust tests against the deployment. Report the highest
   sustained concurrency at a stated p95 latency target and under 1%
   HTTP errors. Save the raw CSVs, graphs, and dashboard screenshots.
5. Use the cloud test results in the bonus design report to calculate
   cost per 1,000 successful requests and compare it with the proposed
   AskBase pricing.

See the [Cloud Run deployment documentation](https://docs.cloud.google.com/run/docs/deploying)
for the deployment procedure.

## Generated files

`index/`, `reteco_data/`, and local virtual environments stay outside
Git. Build the index with `app/build_index.py` using the Economics
corpus under `reteco_data/`. Keep the load-test scripts and evidence in
`loadtest/`.
