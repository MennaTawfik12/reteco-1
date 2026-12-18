"""
Temporal reranking for RETECO Track 1a.

Works with any first-stage TREC run, including the supplied BGE runs.

Important:
- The LLM judges temporal compatibility, not general topical relevance.
- Documents do not need to contain an explicit year to be assessed.
- Penalties are tuned on TRAIN only; the selected penalty is evaluated on DEV.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

YEAR = re.compile(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b")
TEMPORAL_PATTERNS = [
    r"\brecent(?:ly)?\b", r"\bcurrent(?:ly)?\b", r"\bnow\b",
    r"\blatest\b", r"\bhistorical(?:ly)?\b", r"\bpast\b",
    r"\bfuture\b", r"\bbefore\b", r"\bafter\b", r"\bsince\b",
    r"\buntil\b", r"\bbetween\b", r"\bduring\b",
    r"\bprevious(?:ly)?\b", r"\bsubsequent(?:ly)?\b",
    r"\bprior to\b", r"\bfollowing\b", r"\byear(?:s)? ago\b",
    r"\blast (?:year|month|week|decade)\b",
    r"\bin the \d{4}s\b",
]
TEMPORAL_REGEX = re.compile("|".join(TEMPORAL_PATTERNS), re.I)


def has_temporal_cue(question):
    return bool(YEAR.search(question) or TEMPORAL_REGEX.search(question))


def minmax(values):
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


class TemporalLLMReranker:

    SYSTEM_PROMPT = """
You are a temporal information retrieval evaluator.
Judge ONLY whether the document conflicts with the time period or temporal
relationship requested by the question. Do not judge topical relevance.
A document does not need to mention a year to be compatible.

Answer with exactly one word:
YES: the document is compatible with the requested time, or you are unsure.
NO: the document clearly describes a different time period than the question asks about.
"""

    def __init__(self, model_name, batch_size=4, max_question_tokens=800,
                 max_document_tokens=1100, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_question_tokens = max_question_tokens
        self.max_document_tokens = max_document_tokens

        # Left padding is required: we read the logits of the LAST position of each prompt.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        except TypeError:  # older transformers call the argument torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

        # First generated token after the assistant tag has NO leading space.
        self.no_id = self._single_token("NO")
        self.yes_id = self._single_token("YES")

        print(f"LLM loaded on {self.device}")
        print(f"YES token: {self.yes_id} | NO token: {self.no_id}")

    def _single_token(self, word):
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"'{word}' is not a single token for this tokenizer: {ids}. "
                "Use another answer word (e.g. 'Yes'/'No') or another model."
            )
        return ids[0]

    def _truncate(self, text, limit):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= limit:
            return text
        return self.tokenizer.decode(ids[:limit], skip_special_tokens=True)

    def _build_prompt(self, question, document):
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(
                {"question": question, "document": document}, ensure_ascii=False)},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)

    def score(self, question, documents):
        """P(YES) for every document, from batched forward passes."""
        question = self._truncate(question, self.max_question_tokens)
        prompts = [
            self._build_prompt(question, self._truncate(d, self.max_document_tokens))
            for d in documents
        ]
        results = []
        with self.torch.inference_mode():
            for start in range(0, len(prompts), self.batch_size):
                batch = self.tokenizer(
                    prompts[start:start + self.batch_size],
                    padding=True, add_special_tokens=False, return_tensors="pt",
                ).to(self.device)
                try:
                    logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits
                except TypeError:  # older transformers without logits_to_keep
                    logits = self.model(**batch, use_cache=False).logits
                # softmax over just the two answer tokens: index 0 = NO, index 1 = YES
                two = logits[:, -1, [self.no_id, self.yes_id]].float().softmax(dim=-1)[:, 1]
                results.extend(two.cpu().tolist())
        return results


def read_trec(path):
    run = {}
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, doc_id, _, score, _ = parts[:6]
            try:
                score = float(score)
            except ValueError:
                raise ValueError(f"Invalid score at {path}:{line_no}: {score}")
            run.setdefault(qid, []).append((doc_id, score))
    for qid in run:
        run[qid].sort(key=lambda item: item[1], reverse=True)
    return run


def collect_llm_scores(run, questions, documents, scorer, top_k):
    probabilities = {}
    temporal_query_count = 0
    scored_pair_count = 0

    for qid, ranked in run.items():
        question = questions.get(qid)
        if question is None or not has_temporal_cue(question):
            continue

        temporal_query_count += 1
        head = sorted(ranked, key=lambda x: x[1], reverse=True)[:top_k]
        valid = [(doc_id, documents[doc_id]) for doc_id, _ in head
                 if doc_id in documents]
        if not valid:
            continue

        doc_ids = [doc_id for doc_id, _ in valid]
        texts = [text for _, text in valid]
        scores = scorer(question, texts)

        if len(scores) != len(doc_ids):
            raise RuntimeError("LLM scorer returned a different number of scores.")

        probabilities[qid] = dict(zip(doc_ids, scores))
        scored_pair_count += len(doc_ids)

    print(f"Temporal queries found in run: {temporal_query_count}")
    print(f"Query-document pairs scored: {scored_pair_count}")
    return probabilities


def apply_penalty(run, probabilities, top_k, penalty):
    """Rerank only top-K; keep documents outside top-K below the reranked head."""
    output = {}
    for qid, ranked in run.items():
        ranked = sorted(ranked, key=lambda x: x[1], reverse=True)
        head, tail = ranked[:top_k], ranked[top_k:]
        normalized = minmax([score for _, score in head])
        q_probs = probabilities.get(qid, {})

        new_head = []
        for (doc_id, _), base_score in zip(head, normalized):
            p_yes = q_probs.get(doc_id)
            adjusted = (
                base_score - penalty * (1.0 - p_yes)
                if p_yes is not None else base_score
            )
            new_head.append((doc_id, adjusted))

        floor = min((score for _, score in new_head), default=0.0)
        new_tail = [
            (doc_id, floor - 1.0 - i * 1e-6)
            for i, (doc_id, _) in enumerate(tail)
        ]
        output[qid] = new_head + new_tail
    return output


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--domain", required=True)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--data", default=None)
    parser.add_argument("--run", help="Input first-stage TREC run.")
    parser.add_argument("--llm", help="Hugging Face chat model, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--penalties", type=float, nargs="+",
                        default=[0.0, 0.1, 0.2, 0.3, 0.5])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--write", type=float, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()

    if args.top_k <= 0 or args.batch_size <= 0:
        parser.error("--top-k and --batch-size must be positive")
    if any(p < 0 for p in args.penalties):
        parser.error("Penalties must be non-negative")
    if args.data:
        os.environ["RETECO_DATA"] = args.data

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (
        load_corpus, load_qrels, load_topics_1a, ndcg10, write_run
    )
    from query_transforms import normalize_whitespace, strip_html

    questions = {
        qid: normalize_whitespace(strip_html(text))
        for qid, text in load_topics_1a(args.domain, args.split)
    }
    temporal_qids = {
        qid for qid, text in questions.items() if has_temporal_cue(text)
    }

    print("\nRETECO TEMPORAL RERANKING")
    print("=" * 55)
    print(f"Domain: {args.domain} | Split: {args.split}")
    print(f"Total queries: {len(questions)}")
    print(f"Queries with temporal cues: {len(temporal_qids)} "
          f"({100 * len(temporal_qids) / max(len(questions), 1):.0f}%)")

    if args.count_only:
        return
    if not args.run or not args.llm:
        parser.error("--run and --llm are required unless --count-only is used")
    if args.write is not None:
        if args.write not in args.penalties:
            parser.error("--write must match one of --penalties")
        if not args.out:
            parser.error("--out is required when using --write")

    print(f"\nReading BGE/input run: {args.run}")
    run = read_trec(args.run)
    print(f"Queries in run: {len(run)}")

    print("Loading corpus...")
    documents = {
        doc_id: normalize_whitespace(strip_html(text))
        for doc_id, text in load_corpus(args.domain).items()
    }
    print(f"Documents loaded: {len(documents)}")

    qrels = load_qrels(args.domain, args.split, "1a")

    print(f"\nLoading LLM: {args.llm}")
    scorer = TemporalLLMReranker(args.llm, batch_size=args.batch_size)

    started = time.perf_counter()
    probabilities = collect_llm_scores(
        run, questions, documents, scorer.score, args.top_k
    )
    print(f"LLM scoring time: {time.perf_counter() - started:.1f}s")

    # Diagnostic: does the model separate documents at all?
    flat = sorted(p for q in probabilities.values() for p in q.values())
    if flat:
        print(f"P(YES): mean={sum(flat) / len(flat):.3f} min={flat[0]:.3f} "
              f"median={flat[len(flat) // 2]:.3f} max={flat[-1]:.3f}")

    temporal_qrels = {
        qid: qrels[qid]
        for qid in temporal_qids
        if qid in qrels and qid in run
    }

    print("\nRESULTS")
    print(f"{'Penalty':>10} {'Overall nDCG@10':>20} "
          f"{'Temporal-query nDCG@10':>25}")

    generated_runs = {}
    for penalty in args.penalties:
        reranked = apply_penalty(run, probabilities, args.top_k, penalty)
        overall = ndcg10(reranked, qrels)

        temporal_run = {
            qid: reranked[qid]
            for qid in temporal_qrels
            if qid in reranked
        }
        temporal_metric = (
            ndcg10(temporal_run, temporal_qrels)
            if temporal_run and temporal_qrels else float("nan")
        )

        generated_runs[penalty] = reranked
        temporal_text = (
            f"{temporal_metric:.4f}"
            if temporal_metric == temporal_metric else "N/A"
        )
        print(f"{penalty:>10.2f} {overall:>20.4f} {temporal_text:>25}")

    print("\nPenalty 0.00 must equal the plain first-stage nDCG@10 (sanity check).")

    if args.write is not None:
        write_run(
            generated_runs[args.write],
            args.out,
            "bge_temporal_rerank",
        )
        print(f"\nSaved reranked run: {args.out}")

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()