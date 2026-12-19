"""Step T1: temporal-compatibility penalty on top of our best 1b ranking.

Method taken from the 1A team's src/temporal_rerank.py (branch task1a-bm25-experiments), adapted to 1b:
  * only steps whose question (forum post + step) contains a temporal cue are touched
    (a year, or words like before / after / since / recent / during ...);
  * for those steps an instruction-tuned LLM reads each of the current top-K documents and answers
    YES/NO to "does this document conflict with the time period the question asks about?";
  * new score = minmax(current score) - penalty * (1 - P(YES)); the penalty is chosen on TRAIN only.
The LLM judges time, not topical relevance. Penalty 0.0 reproduces the current ranking (sanity check).

Usage (Colab GPU, after rerank_v2.py --backend qwen3 --instruction plain has been run):
  python src/temporal_judge.py --count-only                  # how many steps have a temporal cue (no GPU)
  python src/temporal_judge.py                               # judge = Qwen/Qwen2.5-1.5B-Instruct, top-20
  python src/temporal_judge.py --judge Qwen/Qwen3-1.7B --top-k 30

Base ranking = a teammate's run files instead of our pipeline (e.g. the BGE-small handoff):
  python src/temporal_judge.py --base-trec-dir bge_small_runs        # folder with <domain>_1b_<split>.trec
"""
import argparse, csv, json, os, re, subprocess, time
from collections import defaultdict

from common import load_corpus, load_qrels, load_topics_1b, ndcg10, write_run
from query_transforms import strip_html
from paths import rerank_cache_file, run_file
from rerank_v2 import fuse, minmax
from fuse_models import build_pool

YEAR = re.compile(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b")
TEMPORAL_REGEX = re.compile("|".join([
    r"\brecent(?:ly)?\b", r"\bcurrent(?:ly)?\b", r"\bnow\b", r"\blatest\b", r"\bhistorical(?:ly)?\b",
    r"\bpast\b", r"\bfuture\b", r"\bbefore\b", r"\bafter\b", r"\bsince\b", r"\buntil\b", r"\bbetween\b",
    r"\bduring\b", r"\bprevious(?:ly)?\b", r"\bsubsequent(?:ly)?\b", r"\bprior to\b", r"\bfollowing\b",
    r"\byear(?:s)? ago\b", r"\blast (?:year|month|week|decade)\b", r"\bin the \d{4}s\b"]), re.I)


def has_temporal_cue(text):
    return bool(YEAR.search(text) or TEMPORAL_REGEX.search(text))


def apply_penalty(base, probs, top_k, penalty):
    """base: {step: [(doc, score)]}. Re-score the head only; the tail stays below the head."""
    out = {}
    for s, lst in base.items():
        lst = sorted(lst, key=lambda x: -x[1])
        head, tail = lst[:top_k], lst[top_k:]
        norm = minmax(dict(head))
        p = probs.get(s, {})
        new_head = [(d, norm[d] - penalty * (1.0 - p[d]) if d in p else norm[d]) for d, _ in head]
        floor = min((v for _, v in new_head), default=0.0)
        out[s] = new_head + [(d, floor - 1.0 - i * 1e-6) for i, (d, _) in enumerate(tail)]
    return out


def read_trec(path):
    """TREC run file 'qid Q0 docid rank score tag' -> {qid: [(docid, score)]}."""
    run = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 5:
                run.setdefault(p[0], []).append((p[2], float(p[4])))
    return run


SYSTEM_PROMPT = """You are a temporal information retrieval evaluator.
Judge ONLY whether the document conflicts with the time period or temporal
relationship requested by the question. Do not judge topical relevance.
A document does not need to mention a year to be compatible.

Answer with exactly one word:
YES: the document is compatible with the requested time, or you are unsure.
NO: the document clearly describes a different time period than the question asks about."""


SYSTEM_PROMPT_REL = """You are a retrieval relevance evaluator.
Judge ONLY whether the document is relevant to the question and the step. Ignore dates and time periods completely.

Answer with exactly one word:
YES: the document is relevant to the question and step, or you are unsure.
NO: the document is clearly not relevant."""


class Judge:
    def __init__(self, name, batch=4, max_q=800, max_d=1000, system_prompt=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dt = torch.float32
        if self.dev == "cuda":
            dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(self.dev).eval()
        self.batch, self.max_q, self.max_d = batch, max_q, max_d
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.yes, self.no = self._one("YES"), self._one("NO")

    def _one(self, w):
        ids = self.tok.encode(w, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(f"'{w}' is not a single token for this tokenizer ({ids}); pick another judge model")
        return ids[0]

    def _cut(self, text, n):
        ids = self.tok.encode(text, add_special_tokens=False)
        return text if len(ids) <= n else self.tok.decode(ids[:n], skip_special_tokens=True)

    def _prompt(self, q, d):
        msgs = [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": json.dumps({"question": q, "document": d}, ensure_ascii=False)}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score(self, question, docs):
        """P(YES) per document."""
        torch = self.torch
        q = self._cut(question, self.max_q)
        prompts = [self._prompt(q, self._cut(d, self.max_d)) for d in docs]
        out = []
        with torch.inference_mode():
            for lo in range(0, len(prompts), self.batch):
                b = self.tok(prompts[lo:lo + self.batch], padding=True, add_special_tokens=False,
                             return_tensors="pt").to(self.dev)
                h = self.model.model(**b).last_hidden_state[:, -1, :].float()
                two = h @ self.model.lm_head.weight[[self.no, self.yes]].float().T
                out.extend(two.softmax(dim=-1)[:, 1].cpu().tolist())
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="economics")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--judge", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--prompt", choices=["time", "relevance"], default="time",
                    help="time = temporal compatibility (the method); relevance = control that ignores time")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.8])
    ap.add_argument("--min-gain", type=float, default=0.002, help="keep penalty 0 unless another beats it by this much on train")
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--base-model", default="Qwen/Qwen3-Reranker-0.6B")
    ap.add_argument("--base-tag", default="first_1024_plain")
    ap.add_argument("--base-w", type=float, default=0.5, help="reranker weight of the base ranking (the best one on train)")
    ap.add_argument("--fixed-penalty", type=float, default=None,
                    help="use this penalty instead of choosing one on train (e.g. the one chosen on economics train)")
    ap.add_argument("--base-trec-dir", default=None,
                    help="folder with <domain>_1b_<split>.trec to use as the base ranking (e.g. the BGE-small handoff)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args()

    if a.fixed_penalty is not None:
        a.penalties = sorted(set(a.penalties) | {0.0, a.fixed_penalty})
    corpus = load_corpus(a.domain) if not a.count_only else None
    judge, data = None, {}
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    for split in a.splits:
        rows = load_topics_1b(a.domain, split)
        question = {t: strip_html(q) + "\n\nStep: " + s for t, q, s in rows}
        cue = {t for t, q, s in rows if has_temporal_cue(strip_html(q) + " " + s)}
        print(f"\n=== {a.domain} {split}: {len(rows)} steps, {len(cue)} with a temporal cue ({100 * len(cue) / len(rows):.0f}%)")
        if a.count_only:
            continue

        qrels = load_qrels(a.domain, split, "1b")
        if a.base_trec_dir:
            tp = os.path.join(a.base_trec_dir, f"{a.domain}_1b_{split}.trec")
            if not os.path.exists(tp):
                raise SystemExit(f"missing {tp}")
            base = read_trec(tp)
            miss = [t for t, _, _ in rows if t not in base]
            if miss:
                print(f"  [warn] {len(miss)} steps have no entry in {tp}")
            print(f"  base run: {tp}  nDCG@10 = {ndcg10(base, qrels):.4f}   (must equal the teammate's metrics json)")
        else:
            pool = build_pool(a.domain, split, a.pool)
            cp = rerank_cache_file(a.base_model, a.domain, split, a.base_tag)
            if not os.path.exists(cp):
                raise SystemExit(f"missing {cp}: run rerank_v2.py for the base model first")
            rr = json.load(open(cp))
            base = fuse(pool, rr, a.base_w)

        slug = a.judge.replace("/", "_")
        src = "bgesmall" if a.base_trec_dir else "ours"
        jp = f"scores/temporal_{slug}_{src}_{a.domain}_{split}_top{a.top_k}.json" if a.prompt == "time" \
            else f"scores/temporal_{slug}_{src}_relevance_{a.domain}_{split}_top{a.top_k}.json"   # time-prompt cache name unchanged
        os.makedirs("scores", exist_ok=True)
        probs = json.load(open(jp)) if os.path.exists(jp) else {}
        todo = [t for t in base if t in cue and t not in probs]
        if todo:
            judge = judge or Judge(a.judge, batch=a.batch, system_prompt=SYSTEM_PROMPT if a.prompt == "time" else SYSTEM_PROMPT_REL)
            t0 = time.time()
            for n, t in enumerate(todo, 1):
                head = [d for d, _ in sorted(base[t], key=lambda x: -x[1])[:a.top_k] if d in corpus]
                probs[t] = dict(zip(head, judge.score(question[t], [strip_html(str(corpus[d])) for d in head])))
                if n % 10 == 0 or n == len(todo):
                    json.dump(probs, open(jp, "w"))
                    print(f"    judged {n}/{len(todo)} steps ({time.time() - t0:.0f}s)", flush=True)
        flat = sorted(p for v in probs.values() for p in v.values())
        if flat:
            print(f"  P(YES): mean={sum(flat) / len(flat):.3f} min={flat[0]:.3f} median={flat[len(flat) // 2]:.3f} max={flat[-1]:.3f}")
        data[split] = (base, probs, qrels, cue)

    if a.count_only:
        return

    print("\nnDCG@10  (overall | only steps with a temporal cue)")
    table = {}
    for split, (base, probs, qrels, cue) in data.items():
        sub = {t: r for t, r in qrels.items() if t in cue}
        table[split] = {}
        for p in a.penalties:
            run = apply_penalty(base, probs, a.top_k, p)
            table[split][p] = (ndcg10(run, qrels), ndcg10({t: run[t] for t in sub if t in run}, sub) if sub else float("nan"))
        print(f"  {split}: " + " | ".join(f"p={p}: {o:.4f} | {c:.4f}" for p, (o, c) in table[split].items()))

    sel = "train" if "train" in table else a.splits[0]
    base_score = table[sel][0.0][0] if 0.0 in table[sel] else 0.0
    best = max(a.penalties, key=lambda p: table[sel][p][0])
    if a.fixed_penalty is not None:
        chosen = a.fixed_penalty
        print(f"\nselected penalty = {chosen} (fixed with --fixed-penalty, not tuned on this domain)")
    else:
        chosen = best if table[sel][best][0] >= base_score + a.min_gain else 0.0
        print(f"\nselected penalty = {chosen} (best on {sel}: {best}; needs +{a.min_gain} over penalty 0 to be used)")
    name = f"temporal_{a.judge.split('/')[-1]}_top{a.top_k}" + ("_on_bgesmall" if a.base_trec_dir else "") + ("_RELCONTROL" if a.prompt == "relevance" else "")
    os.makedirs("results", exist_ok=True)
    for split, (base, probs, qrels, cue) in data.items():
        write_run(apply_penalty(base, probs, a.top_k, chosen), run_file(a.domain, split, name), name)
        print(f"  {split}: nDCG@10 = {table[split][chosen][0]:.4f}  (without temporal step: {table[split][0.0][0]:.4f})")
        with open("results/results.csv", "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%F %T"), f"{name}_p{chosen}", "1b", a.domain, split,
                                    f"{table[split][chosen][0]:.4f}", git])


if __name__ == "__main__":
    main()
