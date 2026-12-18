"""Rerank the saved BM25 candidates of every 1b step with a cross-encoder / LLM reranker.

Usage (project root, after save_candidates.py):
  python src/rerank.py --model bge --domain economics --splits train dev
  python src/rerank.py --model qwen --domain economics --splits dev --top 100

Phase 1 (GPU): score (query, document-chunk) pairs. Raw scores are cached in scores/ (resumable).
Phase 2 (cheap): grid over chunk aggregation, BM25 fusion weight and temporal bonus, print nDCG@10.
Results are appended to results/rerank_results.csv.
"""
import argparse, csv, json, math, os, re, time
from tqdm import tqdm
from common import load_corpus, load_topics_1b, load_qrels, ndcg10, write_run
from paths import candidates_file, scores_file
from query_transforms import strip_html

MODELS = {
    "bge":       ("seqcls", "BAAI/bge-reranker-v2-m3"),
    "bge-base":  ("seqcls", "BAAI/bge-reranker-base"),
    "mxbai":     ("seqcls", "mixedbread-ai/mxbai-rerank-base-v1"),
    "qwen":      ("qwen",   "Qwen/Qwen3-Reranker-0.6B"),
    "qwen4b":    ("qwen",   "Qwen/Qwen3-Reranker-4B"),
    "jina":      ("jina",   "jinaai/jina-reranker-v2-base-multilingual"),
    "dummy":     ("dummy",  "word-overlap (pipeline test only)"),
}
INSTRUCTION = ("Given a question about facts that depend on time and one reasoning step of it, judge whether "
               "the document gives information for that step that is valid for the time period the question asks about")


# ----------------------------------------------------------------- rerankers
class DummyReranker:
    def score(self, pairs):
        out = []
        for q, d in pairs:
            qs, ds = set(q.lower().split()), set(d.lower().split())
            out.append(len(qs & ds) / (len(qs) + 1))
        return out


class SeqClsReranker:
    def __init__(self, name, max_len, bs):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch, self.max_len, self.bs = torch, max_len, bs
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=dtype).to(self.dev).eval()

    def score(self, pairs):
        torch = self.torch
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        out = [0.0] * len(pairs)
        with torch.no_grad():
            for s in tqdm(range(0, len(order), self.bs), desc="  rerank", leave=False):
                idx = order[s:s + self.bs]
                enc = self.tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], padding=True,
                               truncation="only_second", max_length=self.max_len,
                               return_tensors="pt").to(self.dev)
                logits = self.model(**enc).logits.float()
                sc = logits.view(-1) if logits.shape[-1] == 1 else logits[:, -1]
                for i, v in zip(idx, sc.cpu().tolist()):
                    out[i] = v
        return out


class JinaReranker:
    """jina-reranker-v2 ships its own scoring code (trust_remote_code); needs `pip install einops`."""
    def __init__(self, name, max_len, bs):
        import torch
        from transformers import AutoModelForSequenceClassification
        self.torch, self.max_len, self.bs = torch, max_len, bs
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        # Newer transformers removed this helper that jina's remote code imports: put it back.
        import transformers.models.xlm_roberta.modeling_xlm_roberta as xlmr
        if not hasattr(xlmr, "create_position_ids_from_input_ids"):
            def create_position_ids_from_input_ids(input_ids, padding_idx, past_key_values_length=0):
                mask = input_ids.ne(padding_idx).int()
                incremental = (torch.cumsum(mask, dim=1).type_as(mask) + past_key_values_length) * mask
                return incremental.long() + padding_idx
            xlmr.create_position_ids_from_input_ids = create_position_ids_from_input_ids
        # No dtype argument: the model's own config code expects a string, not a torch.dtype.
        self.model = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=True)
        self.model = (self.model.half() if self.dev == "cuda" else self.model).to(self.dev).eval()

    def score(self, pairs):
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        out = [0.0] * len(pairs)
        for s in tqdm(range(0, len(order), self.bs), desc="  rerank", leave=False):
            idx = order[s:s + self.bs]
            sc = self.model.compute_score([[pairs[i][0], pairs[i][1]] for i in idx],
                                          max_length=self.max_len, batch_size=len(idx))
            if isinstance(sc, float):
                sc = [sc]
            for i, v in zip(idx, sc):
                out[i] = float(v)
        return out


class QwenReranker:
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name, max_len, bs, instruction):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch, self.max_len, self.bs, self.instruction = torch, max_len, bs, instruction
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.dev).eval()
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)

    def score(self, pairs):
        torch = self.torch
        room = self.max_len - len(self.pre) - len(self.suf)
        bodies = [f"<Instruct>: {self.instruction}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
        ids = [self.pre + self.tok.encode(b, add_special_tokens=False)[:room] + self.suf for b in bodies]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out = [0.0] * len(ids)
        with torch.no_grad():
            for s in tqdm(range(0, len(order), self.bs), desc="  rerank", leave=False):
                idx = order[s:s + self.bs]
                batch = self.tok.pad({"input_ids": [ids[i] for i in idx]}, padding=True,
                                     return_tensors="pt").to(self.dev)
                logits = self.model(**batch).logits[:, -1, :].float()
                two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1)
                p_yes = torch.log_softmax(two, dim=1)[:, 1]
                for i, v in zip(idx, p_yes.cpu().tolist()):
                    out[i] = v
        return out


def build_reranker(key, args):
    kind, name = MODELS[key]
    if kind == "dummy":
        return DummyReranker()
    if kind == "qwen":
        return QwenReranker(name, args.max_len, args.batch, args.instruction)
    if kind == "jina":
        return JinaReranker(name, args.max_len, args.batch)
    return SeqClsReranker(name, args.max_len, args.batch)


# ----------------------------------------------------------------- helpers
def chunks(text, n, size, stride):
    w = text.split()
    out = []
    for i in range(n):
        st = i * stride
        if i > 0 and st >= len(w):
            break
        out.append(" ".join(w[st:st + size]))
    return out or [""]


YEAR = re.compile(r"\b(1[5-9]\d\d|20[0-3]\d)\b")


def years(text):
    return {int(y) for y in YEAR.findall(text)}


def minmax(d):
    if not d:
        return {}
    lo, hi = min(d.values()), max(d.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 0.0 for k, v in d.items()}


def aggregate(chunk_scores, how):
    if how == "first":
        return chunk_scores[0]
    if how == "mean":
        return sum(chunk_scores) / len(chunk_scores)
    return max(chunk_scores)


# ----------------------------------------------------------------- phase 1
def compute_scores(args, model_key, domain, split, cands, corpus):
    tag = f"top{args.top}_c{args.chunks}_w{args.chunk_words}_s{args.stride}"
    path = scores_file(model_key, domain, split, tag)
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = [t for t in cands if t not in cache]
    if todo:
        rr = build_reranker(model_key, args)
        for g in range(0, len(todo), args.group):
            group = todo[g:g + args.group]
            pairs, back = [], []
            for t in group:
                for d, _ in cands[t]["docs"][:args.top]:
                    for ci, ch in enumerate(chunks(corpus.get(d, ""), args.chunks, args.chunk_words, args.stride)):
                        pairs.append((cands[t]["query"], ch))
                        back.append((t, d, ci))
            print(f"  {domain} {split}: scoring steps {g + 1}-{g + len(group)} of {len(todo)} ({len(pairs)} pairs)")
            scores = rr.score(pairs)
            for t in group:
                cache[t] = {}
            for (t, d, ci), s in zip(back, scores):
                cache[t].setdefault(d, []).append(s)
            json.dump(cache, open(path, "w"))
    return cache


# ----------------------------------------------------------------- phase 2
def make_run(cands, caches, posts, corpus, top, agg, alpha, tw, doc_years):
    run = {}
    for t, c in cands.items():
        docs = c["docs"]
        head = docs[:top]
        bm = minmax({d: s for d, s in head})
        per_model = [minmax({d: aggregate(c[t][d], agg) for d, _ in head}) for c in caches]
        rr = {d: sum(m[d] for m in per_model) / len(per_model) for d, _ in head}
        qy = years(c["step"]) or years(posts.get(t, ""))
        final = {}
        for d, _ in head:
            prox = 0.0
            if tw and qy:
                dy = doc_years.setdefault(d, years(corpus.get(d, "")))
                if dy:
                    prox = sum(max(math.exp(-abs(y - z) / 3.0) for z in dy) for y in qy) / len(qy)
            final[d] = alpha * rr[d] + (1 - alpha) * bm[d] + tw * prox
        lo = min(final.values()) if final else 0.0
        ranked = [(d, s) for d, s in final.items()]
        ranked += [(d, lo - 1 - 1e-6 * i) for i, (d, _) in enumerate(docs[top:])]
        run[t] = ranked
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bge",
                   help="one of %s, or several joined by + (e.g. bge+qwen+mxbai) to average their scores" % list(MODELS))
    p.add_argument("--domain", default="economics")
    p.add_argument("--splits", nargs="+", default=["train", "dev"])
    p.add_argument("--top", type=int, default=100, help="how many BM25 candidates to rerank")
    p.add_argument("--chunks", type=int, default=3, help="passages scored per document")
    p.add_argument("--chunk_words", type=int, default=180)
    p.add_argument("--stride", type=int, default=140)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--group", type=int, default=25, help="steps per checkpoint")
    p.add_argument("--instruction", default=INSTRUCTION)
    p.add_argument("--agg", nargs="+", default=["first", "max"])
    p.add_argument("--alpha", nargs="+", type=float, default=[0.6, 0.8, 1.0])
    p.add_argument("--tw", nargs="+", type=float, default=[0.0, 0.1],
                   help="temporal bonus weight (0 = off)")
    a = p.parse_args()
    bad = [m for m in a.model.split("+") if m not in MODELS]
    if bad:
        raise SystemExit(f"unknown model(s): {bad}")

    corpus = load_corpus(a.domain)
    os.makedirs("results", exist_ok=True)
    new = not os.path.exists("results/rerank_results.csv")
    out = open("results/rerank_results.csv", "a", newline="")
    w = csv.writer(out)
    if new:
        w.writerow(["time", "model", "domain", "split", "top", "chunks", "agg", "alpha", "temporal_w",
                    "ndcg10", "bm25_ndcg10"])
    for split in a.splits:
        cands = json.load(open(candidates_file(a.domain, split)))
        posts = {t: strip_html(q) for t, q, _s in load_topics_1b(a.domain, split)}
        qrels = load_qrels(a.domain, split, "1b")
        caches = [compute_scores(a, m, a.domain, split, cands, corpus) for m in a.model.split("+")]
        base = ndcg10({t: [(d, s) for d, s in c["docs"]] for t, c in cands.items()}, qrels)
        print(f"\n{a.domain} {split} | {a.model} | BM25 (our query) nDCG@10 = {base:.4f}")
        doc_years, rows = {}, []
        for agg in a.agg:
            for alpha in a.alpha:
                for tw in a.tw:
                    run = make_run(cands, caches, posts, corpus, a.top, agg, alpha, tw, doc_years)
                    score = ndcg10(run, qrels)
                    rows.append((score, agg, alpha, tw))
                    w.writerow([time.strftime("%F %T"), a.model, a.domain, split, a.top, a.chunks, agg,
                                alpha, tw, f"{score:.4f}", f"{base:.4f}"])
                    if len(a.agg) * len(a.alpha) * len(a.tw) == 1:
                        write_run(run, f"runs/rerank_{a.model}_{a.domain}_{split}.trec", f"rerank_{a.model}")
        print(f"  {'agg':<6}{'alpha':>6}{'tw':>6}{'nDCG@10':>10}")
        for score, agg, alpha, tw in sorted(rows, reverse=True):
            print(f"  {agg:<6}{alpha:>6}{tw:>6}{score:>10.4f}")
    out.close()


if __name__ == "__main__":
    main()
