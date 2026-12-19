"""Step R2: rerank the BM25 + BGE-small candidate pool of every 1b step with a cross-encoder.

Usage (Colab GPU, project root, after save_candidates.py and dense_candidates.py):
  python src/rerank_v2.py                                   # economics, train + dev, bge-reranker-v2-m3
  python src/rerank_v2.py --mode windows                    # also read later parts of long documents
  python src/rerank_v2.py --pool 50 --max-len 512           # quicker, smaller run

What it does
  1. pool    : fuse the BM25 and BGE-small top lists with reciprocal rank fusion (RRF) and keep the
               top --pool documents per step (falls back to BM25 only if the dense file is missing).
  2. score   : the cross-encoder scores every (query, document) pair. Raw scores are cached in
               scores/, so changing weights or pool size later costs nothing.
  3. fuse    : final = w * minmax(reranker) + (1 - w) * minmax(RRF pool score), for several w.
  4. select  : w is chosen on TRAIN only; dev is then reported as a check (dev has only 51 steps).

Model: BAAI/bge-reranker-v2-m3 (Chen et al., BGE M3-Embedding, 2024), used through Hugging Face
transformers. Query = the final 1b query (20-word title + step), identical to the retrieval query.
"""
import argparse, csv, json, os, subprocess, time
from collections import defaultdict

from common import load_corpus, load_qrels, ndcg10, write_run
from query_transforms import strip_html
from paths import candidates_file, dense_file, rerank_cache_file, run_file


# ------------------------------------------------------------------ pool and fusion
def rrf(rank_lists, k=60):
    """rank_lists: [[(doc, score), ...], ...] each sorted best-first -> [(doc, rrf_score)] best-first."""
    s = defaultdict(float)
    for lst in rank_lists:
        for r, (d, _) in enumerate(lst, 1):
            s[d] += 1.0 / (k + r)
    return sorted(s.items(), key=lambda x: -x[1])


def minmax(d):
    """{doc: score} -> {doc: score scaled to [0, 1]} (all-equal scores -> 0.5)."""
    if not d:
        return {}
    lo, hi = min(d.values()), max(d.values())
    if hi - lo < 1e-12:
        return {k: 0.5 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def fuse(pool, rr, w):
    """pool: {step: [(doc, rrf)]}, rr: {step: {doc: reranker score}} -> run {step: [(doc, final)]}."""
    run = {}
    for s, lst in pool.items():
        a = minmax({d: rr[s][d] for d, _ in lst})
        b = minmax(dict(lst))
        run[s] = [(d, w * a[d] + (1 - w) * b[d]) for d, _ in lst]
    return run


def gold_recall(run, qrels, cut):
    out = []
    for q, rel in qrels.items():
        gold = {d for d, r in rel.items() if r > 0}
        if gold:
            top = {d for d, _ in run.get(q, [])[:cut]}
            out.append(len(gold & top) / len(gold))
    return sum(out) / len(out)


# ------------------------------------------------------------------ scorer
class Scorer:
    def __init__(self, name, max_len, batch):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, torch_dtype=torch.float16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()
        self.max_len, self.batch = max_len, batch

    def windows(self, text, size=400, stride=300, cap=4):
        t = self.tok.encode(text, add_special_tokens=False)
        out = []
        for s in range(0, max(len(t), 1), stride):
            out.append(self.tok.decode(t[s:s + size], skip_special_tokens=True))
            if s + size >= len(t) or len(out) >= cap:
                break
        return out

    def score(self, pairs):
        """pairs: [(query, doc_text)] -> [float]. Sorted by length for speed, order restored."""
        torch = self.torch
        enc = [self.tok(q, d, truncation="only_second", max_length=self.max_len) for q, d in pairs]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]["input_ids"]))
        out = [0.0] * len(enc)
        with torch.no_grad():
            for lo in range(0, len(order), self.batch):
                idx = order[lo:lo + self.batch]
                b = self.tok.pad([enc[i] for i in idx], return_tensors="pt").to(self.dev)
                logits = self.model(**b).logits.view(-1).float().cpu().tolist()
                for i, v in zip(idx, logits):
                    out[i] = v
        return out


INSTRUCTIONS = {
    "plain": "Given a forum question about economics and one retrieval step, judge whether the document "
             "contains information that answers the step.",
    "time": "Given a forum question about economics and one retrieval step, judge whether the document "
            "contains information that answers the step AND is valid for the time period the question "
            "refers to. Pay attention to dates and years, and to whether the information is current or "
            "outdated for that period.",
}


class QwenScorer(Scorer):
    """Qwen3-Reranker (causal LM answering yes/no). Score = logit(yes) - logit(no)."""
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
              "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
              "<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name, max_len, batch, instruction):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        dt = torch.float32
        if self.dev == "cuda":
            dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # T4/P100: fp16
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(self.dev).eval()
        self.max_len, self.batch, self.instruction = max_len, batch, instruction
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)

    def score(self, pairs):
        torch = self.torch
        budget = self.max_len - len(self.pre) - len(self.suf)
        ids = []
        for q, d in pairs:
            body = self.tok.encode(f"<Instruct>: {self.instruction}\n<Query>: {q}\n<Document>: {d}",
                                   add_special_tokens=False)[:budget]   # cut the end of the document
            ids.append(self.pre + body + self.suf)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out = [0.0] * len(ids)
        with torch.no_grad():
            for lo in range(0, len(order), self.batch):
                idx = order[lo:lo + self.batch]
                b = self.tok.pad({"input_ids": [ids[i] for i in idx]}, padding=True,
                                 return_tensors="pt").to(self.dev)
                # only the last position and only the yes/no rows of the output layer are needed;
                # model(**b).logits would build [batch, tokens, 151k vocab] (about 5 GB) for nothing
                h = self.model.model(**b).last_hidden_state[:, -1, :].float()
                two = h @ self.model.lm_head.weight[[self.no, self.yes]].float().T
                diff = (two[:, 1] - two[:, 0]).cpu().tolist()
                for i, v in zip(idx, diff):
                    out[i] = v
        if any(v != v for v in out):
            print("[warn] NaN scores (fp16 overflow?) - rerun with a GPU that supports bf16 or use the 0.6B model")
        return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="economics")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--backend", choices=["cross", "qwen3"], default="cross",
                    help="cross: sequence-classification cross-encoder (bge-reranker); qwen3: Qwen3-Reranker")
    ap.add_argument("--model", default=None, help="default: bge-reranker-v2-m3 (cross) / Qwen3-Reranker-0.6B (qwen3)")
    ap.add_argument("--instruction", choices=list(INSTRUCTIONS), default="time", help="qwen3 only")
    ap.add_argument("--pool", type=int, default=100, help="documents per step sent to the reranker")
    ap.add_argument("--mode", choices=["first", "windows"], default="first",
                    help="first: one pass over the start of the document; windows: score up to 4 windows, take max")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0])
    ap.add_argument("--select-w", type=float, default=None,
                    help="use this reranker weight instead of choosing one on train (e.g. the one chosen on economics train)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.model = a.model or ("BAAI/bge-reranker-v2-m3" if a.backend == "cross" else "Qwen/Qwen3-Reranker-0.6B")

    if a.select_w is not None and a.select_w not in a.weights:
        a.weights.append(a.select_w)
    tag = f"{a.mode}_{a.max_len}" + (f"_{a.instruction}" if a.backend == "qwen3" else "") + (f"_{a.tag}" if a.tag else "")
    run_name = f"rerank_v2_{a.model.split('/')[-1]}_{tag}_pool{a.pool}"
    corpus = load_corpus(a.domain)
    scorer = None
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    per_split = {}   # split -> (pool, rr, qrels)
    for split in a.splits:
        bm = json.load(open(candidates_file(a.domain, split), encoding="utf-8"))
        qrels = load_qrels(a.domain, split, "1b")
        have_dense = os.path.exists(dense_file(a.domain, split))
        dn = json.load(open(dense_file(a.domain, split), encoding="utf-8")) if have_dense else {}
        if not have_dense:
            print(f"[warn] no dense candidates for {split}; pool = BM25 only")

        pool = {}
        for s in bm:
            lists = [bm[s]["docs"]] + ([dn[s]["docs"]] if have_dense else [])
            pool[s] = rrf(lists)[:a.pool]

        print(f"\n=== {a.domain} {split}: {len(pool)} steps, pool {a.pool}")
        bm_run = {s: bm[s]["docs"] for s in bm}
        print(f"  gold recall in pool       : {gold_recall(pool, qrels, a.pool):.3f}   "
              f"(BM25 top-{a.pool} alone: {gold_recall(bm_run, qrels, a.pool):.3f})")

        cache_path = rerank_cache_file(a.model, a.domain, split, f"{tag}")
        cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
        todo = [(s, d) for s, lst in pool.items() for d, _ in lst if d not in cache.get(s, {})]
        print(f"  pairs to score: {len(todo)} (cached: {sum(len(v) for v in cache.values())})")
        if todo:
            ml = a.max_len if a.mode == "first" else (512 if a.backend == "cross" else 768)
            scorer = scorer or (Scorer(a.model, ml, a.batch) if a.backend == "cross"
                                else QwenScorer(a.model, ml, a.batch, INSTRUCTIONS[a.instruction]))
            t0 = time.time()
            by_step = defaultdict(list)
            for s, d in todo:
                by_step[s].append(d)
            for n, (s, docs) in enumerate(by_step.items(), 1):
                q = bm[s]["query"]
                pairs, owner = [], []
                for d in docs:
                    text = strip_html(str(corpus[d]))
                    for w in ([text] if a.mode == "first" else scorer.windows(text)):
                        pairs.append((q, w)); owner.append(d)
                sc = scorer.score(pairs)
                best = {}
                for d, v in zip(owner, sc):
                    best[d] = max(v, best.get(d, -1e9))
                cache.setdefault(s, {}).update(best)
                if n % 10 == 0 or n == len(by_step):
                    json.dump(cache, open(cache_path, "w"))
                    print(f"    {n}/{len(by_step)} steps  ({time.time() - t0:.0f}s)", flush=True)
        per_split[split] = (pool, cache, qrels, bm_run)

    # ---- evaluation: weight sweep, selected on train only
    print("\nnDCG@10 (reranker weight w; w=0 is the RRF pool order without reranker)")
    table = {}
    for split, (pool, rr, qrels, bm_run) in per_split.items():
        table[split] = {w: ndcg10(fuse(pool, rr, w), qrels) for w in a.weights}
        print(f"  {split}: BM25-only {ndcg10(bm_run, qrels):.4f} | " +
              " | ".join(f"w={w}: {table[split][w]:.4f}" for w in a.weights))

    os.makedirs("results", exist_ok=True)
    with open("results/sweeps.csv", "a", newline="") as f:   # every system, every split: used by the 13-domain notebook
        wr = csv.writer(f)
        for split, (pool, rr, qrels, bm_run) in per_split.items():
            wr.writerow([time.strftime("%F %T"), run_name, a.domain, split, "bm25_only", f"{ndcg10(bm_run, qrels):.4f}"])
            for w in a.weights:
                wr.writerow([time.strftime("%F %T"), run_name, a.domain, split, f"w={w}", f"{table[split][w]:.4f}"])

    if a.select_w is not None:
        best_w = a.select_w
        print(f"\nselected w = {best_w} (fixed with --select-w, not tuned on this domain)")
    else:
        sel_split = "train" if "train" in table else next(iter(table))
        best_w = max(a.weights, key=lambda w: table[sel_split][w])
        print(f"\nselected w = {best_w} (best on {sel_split})")

    os.makedirs("results", exist_ok=True)
    for split, (pool, rr, qrels, _) in per_split.items():
        run = fuse(pool, rr, best_w)
        write_run(run, run_file(a.domain, split, run_name), run_name)
        sc = table[split][best_w]
        print(f"  {split}: nDCG@10 = {sc:.4f}")
        with open("results/results.csv", "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%F %T"), f"{run_name}_w{best_w}", "1b",
                                    a.domain, split, f"{sc:.4f}", git])


if __name__ == "__main__":
    main()
