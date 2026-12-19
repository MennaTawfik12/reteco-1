# AskBase cloud deployment bonus

AskBase searches Economics passages from RETECO Track 1a using chunked BGE-small and tuned BM25. The interface displays the passages, the retriever used, and the search time reported by the app. [Hosted AskBase demo](https://huggingface.co/spaces/berry-26/askbase-demo)

## Local and hosted implementations

| Environment | Implementation |
| --- | --- |
| Local Docker | FastAPI and Uvicorn on port 8000. The image uses Python 3.12, CPU PyTorch, and Java for BM25. It includes the BGE checkpoint and copies the prebuilt Economics index and corpus from the Docker build context. |
| Hugging Face Spaces | Gradio exposes the hosted search interface and API. ZeroGPU runs the BGE query encoder. CPU scoring ranks the prebuilt Economics embeddings, and BM25 runs on CPU. The Space loads its uploaded index and downloads the public Economics corpus at startup. |

| Repository path | Purpose |
| --- | --- |
| `app/api.py`, `app/static/` | Local FastAPI endpoints and browser interface |
| `app/search.py` | Local BGE/BM25 routing, caching, and model concurrency limits |
| `app/build_index.py` | Builds the Economics embedding index |
| `Dockerfile`, `requirements-docker.txt` | Builds the CPU inference container |
| `loadtest/` | Local Locust scripts and saved rehearsal results |

The running Gradio deployment files are available on the [Hugging Face Space repository](https://huggingface.co/spaces/berry-26/askbase-demo/tree/main).

## Run locally with Docker

The Docker build expects these generated files in the repository checkout:

```bash
ls reteco_data/track1_tempo/economics/documents.jsonl \
   index/economics/embeddings.npy \
   index/economics/chunk_docs.npy \
   index/economics/doc_ids.json
```

If the corpus is present and the index is missing, activate your project Python environment and run `python app/build_index.py`. Download the Economics files from the official dataset if needed. [RETECO dataset](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027)

```bash
docker build -t reteco-app .
docker run --rm -p 127.0.0.1:8000:8000 reteco-app
```

Open `http://localhost:8000`. To check the local API, run these commands in a second terminal:

```bash
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/ready
curl -fsS -G --data-urlencode 'q=What causes inflation?' http://localhost:8000/search
```

To demonstrate local BM25 fallback, launch a second container with BGE disabled for requests and search on port 8001:

```bash
docker run --rm -e MODEL_OFF=1 -p 127.0.0.1:8001:8000 reteco-app
```

The local container still initializes BGE at startup. The recorded Docker demo shows fallback after initialization. Keep the legacy admin switch on the local test service.

## Hosted demo

On the [AskBase Space](https://huggingface.co/spaces/berry-26/askbase-demo), search for **What causes inflation?** with the outage checkbox cleared. Check **Simulate BGE outage for this search** and repeat the query to see BM25. Clear the checkbox and repeat it again to see BGE. The recording shows this sequence on the hosted application.

The checkbox applies to an individual search. The separate timed test control uses the `ASKBASE_OUTAGE_KEY` Space secret and is designed to bypass BGE across incoming searches for 60 seconds.

## Local Docker benchmark

| Concurrent users | p95 end-to-end latency | Fallback rate |
| ---: | ---: | ---: |
| 5 | 830 ms | 0.5% |
| 10 | 1,100 ms | 6.9% |

A separate local 180-second run recorded **625 requests and zero failures**, including a 60-second model-off window served by BM25. [Local Locust artifacts](loadtest/)

```bash
python loadtest/make_queries.py
bash loadtest/step_test.sh http://127.0.0.1:8000 run1 "5 10 20 40"
```

## Hosted Hugging Face benchmark

Locust 2.48.0 sent ordinary search requests to the hosted Gradio API. Each simulated user waited 2–4 seconds between requests. The table reports end-to-end response times, including network and queue time.

| Run | Users | Requests | Failures | BGE / BM25 | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal retry, 90 s | 1 | 15 | 0 | 15 / 0 | 2.6 s | 7.8 s |
| Outage-labeled run, 180 s | 1 | 29 | 0 | 29 / 0 | 2.2 s | 9.5 s |

The first Locust attempt stopped at a local TLS initialization error with zero recorded requests. The table uses the completed runs in the supplied cloud results archive. The outage-labeled run recorded BGE for all 29 searches, so timed model-off behavior under cloud traffic remains unverified. At a reference target of 1.5 s p95 and under 1% errors, no tested concurrency level met both thresholds. The highest tested cloud level was one user.

### Reproduce hosted measurements

Use the separately supplied cloud test kit. In its `run-locally` folder, use the updated `locustfile.py` and run:

```bash
python -m pip install locust gradio_client
mkdir -p results
LOCUST_SKIP_MONKEY_PATCH=1 python -m locust -f locustfile.py \
  --headless -u 1 -r 1 -t 90s \
  --csv results/normal_1_retry --csv-full-history
```

For a timed-outage test, start a 180-second load run and call `python start_outage.py` from a second terminal while Locust is active. Enter the operator key privately. Save the CSVs and the returned UTC expiry time. A successful test should show BGE before the window, `search/BM25/timed-outage` during it, and BGE after expiry. BM25 results with passages count as successful searches.

## Credits and generated files

The app uses the public RETECO Economics corpus, BGE-small, and BM25 code adapted from the official starter kit. The corpus, generated embeddings, virtual environments, and credentials stay outside this Git branch. AI assistants helped adapt the prototype for Gradio and ZeroGPU, debug the deployment, prepare the load-test scripts, and review the reporting evidence. [RETECO dataset and license](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027) · [Starter kit](https://github.com/DataScienceUIBK/RETECO) · [BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5)
