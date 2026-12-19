"""Step R1: dense candidates for every 1b step with chunked BGE-small (same idea as 1a).

Usage (Colab GPU, project root):
  python src/dense_candidates.py                       # economics, train + dev
  python src/dense_candidates.py --domain iota

Reads  candidates/<domain>_1b_<split>.json   (made by save_candidates.py; gives the final
       query text of every step, so BM25 and dense use exactly the same query)
Writes candidates/dense_<domain>_1b_<split>.json  {step_id: {"docs": [[doc_id, score], ...]}}
Prints recall of the gold documents for BM25, dense, and their union.

Model: BAAI/bge-small-en-v1.5 (Xiao et al., C-Pack, 2023). Documents are HTML-stripped and cut
into 450-token chunks with 64 overlap; a document's score is its best chunk.
"""
import argparse, json, os
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from common import load_corpus, load_qrels
from query_transforms import strip_html
from paths import candidates_file, dense_file

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def build_chunks(corpus, tok, size=450, overlap=64):
    ids = list(corpus.keys())
    step = size - overlap
    texts, owner = [], []
    for i, d in enumerate(tqdm(ids, desc="chunking")):
        t = tok.encode(strip_html(str(corpus[d])), add_special_tokens=False) or [tok.unk_token_id or 0]
        for s in range(0, len(t), step):
            texts.append(tok.decode(t[s:s + size], skip_special_tokens=True))
            owner.append(i)
            if s + size >= len(t):
                break
    return ids, texts, np.array(owner, dtype=np.int64)


def gold_recall(cands, qrels, cut):
    out = []
    for q, rel in qrels.items():
        gold = {d for d, r in rel.items() if r > 0}
        if gold:
            top = {d for d, _ in cands.get(q, [])[:cut]}
            out.append(len(gold & top) / len(gold))
    return sum(out) / len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="economics")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--k", type=int, default=200)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=dev)
    if dev == "cuda":
        model.half()
    tok = AutoTokenizer.from_pretrained(MODEL)

    os.makedirs("cache", exist_ok=True)
    emb_path = f"cache/bgesmall_{a.domain}_emb.npy"
    meta_path = f"cache/bgesmall_{a.domain}_meta.npz"
    corpus = load_corpus(a.domain)
    if os.path.exists(emb_path) and os.path.exists(meta_path):
        emb = np.load(emb_path)
        m = np.load(meta_path, allow_pickle=True)
        ids, owner = list(m["ids"]), m["owner"]
        print(f"loaded cached chunk embeddings: {emb.shape}")
    else:
        ids, texts, owner = build_chunks(corpus, tok)
        print(f"{len(ids)} docs -> {len(texts)} chunks")
        emb = model.encode(texts, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True).astype(np.float16)
        np.save(emb_path, emb)
        np.savez(meta_path, ids=np.array(ids, dtype=object), owner=owner)

    E = torch.tensor(emb, device=dev, dtype=torch.float16 if dev == "cuda" else torch.float32)
    own = torch.tensor(owner, device=dev)
    n_docs = len(ids)

    for split in a.splits:
        bm = json.load(open(candidates_file(a.domain, split), encoding="utf-8"))
        qrels = load_qrels(a.domain, split, "1b")
        sids = list(bm.keys())
        qtexts = [QUERY_PREFIX + bm[s]["query"] for s in sids]
        qemb = model.encode(qtexts, batch_size=32, normalize_embeddings=True, convert_to_tensor=True,
                            device=dev).to(E.dtype)
        out, dense_run = {}, {}
        for lo in tqdm(range(0, len(sids), 8), desc=f"search {split}"):
            sims = qemb[lo:lo + 8] @ E.T                           # [B, chunks]
            best = torch.full((sims.shape[0], n_docs), -1e4, device=dev, dtype=sims.dtype)
            best.scatter_reduce_(1, own.expand(sims.shape[0], -1), sims, reduce="amax")
            sc, ix = best.float().topk(a.k, dim=1)
            for b in range(sims.shape[0]):
                s = sids[lo + b]
                docs = [[ids[j], float(v)] for j, v in zip(ix[b].tolist(), sc[b].tolist())]
                out[s] = {"docs": docs}
                dense_run[s] = docs
        with open(dense_file(a.domain, split), "w", encoding="utf-8") as f:
            json.dump(out, f)

        bm_run = {s: bm[s]["docs"] for s in sids}
        union = {s: bm_run[s][:100] + dense_run[s][:100] for s in sids}  # crude union, dup ok for recall
        print(f"\n{a.domain} {split}: {len(sids)} steps")
        for name, run in (("BM25", bm_run), ("BGE-small", dense_run)):
            print("  " + name.ljust(10) + "  ".join(f"recall@{c}={gold_recall(run, qrels, c):.3f}" for c in (10, 50, 100, 200)))
        print(f"  union(top100+top100) recall={gold_recall(union, qrels, 200):.3f}")
        print(f"  saved {dense_file(a.domain, split)}")


if __name__ == "__main__":
    main()
