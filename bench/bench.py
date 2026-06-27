"""Tiny benchmark runner for llama.cpp server models.

Supports multiple-choice tasks (PIQA, HellaSwag, ARC-easy, ARC-challenge)
using either:
  - /score endpoint (fast, requires patched llama.cpp)
  - forced-token scoring via /completion + logit_bias (slow, stock llama.cpp)

Usage:
    python bench.py --url http://127.0.0.1:8010 --task piqa --mode score
    python bench.py --url http://127.0.0.1:8002 --task piqa --mode forced --limit 10
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import requests
from tqdm import tqdm


# -----------------------------------------------------------------------
# Task definitions
# -----------------------------------------------------------------------

@dataclass
class TaskSpec:
    name: str
    dataset_path: str
    dataset_config: Optional[str] = None
    dataset_split: str = "validation"
    doc_to_text: Callable[[dict], str] = field(default=lambda d: "")
    doc_to_choices: Callable[[dict], list[str]] = field(default=lambda d: [])
    doc_to_label: Callable[[dict], int] = field(default=lambda d: 0)
    metrics: list[str] = field(default_factory=lambda: ["acc", "acc_norm"])


def piqa_spec() -> TaskSpec:
    return TaskSpec(
        name="piqa",
        dataset_path="baber/piqa",
        doc_to_text=lambda d: f"Question: {d['goal']}\nAnswer:",
        doc_to_choices=lambda d: [d["sol1"], d["sol2"]],
        doc_to_label=lambda d: int(d["label"]),
    )


def hellaswag_spec() -> TaskSpec:
    def _ctx(d):
        return d["activity_label"] + ": " + d["ctx"] + "\nAnswer:"
    def _choices(d):
        return d["endings"]
    def _label(d):
        return int(d["label"])
    return TaskSpec(
        name="hellaswag",
        dataset_path="Rowan/hellaswag",
        dataset_split="validation",
        doc_to_text=_ctx,
        doc_to_choices=_choices,
        doc_to_label=_label,
    )


def arc_spec(variant: str = "ARC-Easy") -> TaskSpec:
    def _ctx(d):
        choices_text = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(d["choices"]["text"]))
        return f"Question: {d['question']}\n{choices_text}\nAnswer:"
    def _choices(d):
        # The answerKey is a letter (A/B/C/D) or a number; map to index
        labels = d["choices"]["label"]
        key = d["answerKey"]
        return [f" {c}" for c in d["choices"]["text"]]
    def _label(d):
        labels = d["choices"]["label"]
        key = d["answerKey"]
        return labels.index(key)
    return TaskSpec(
        name=variant.lower().replace("-", "_"),
        dataset_path="allenai/ai2_arc",
        dataset_config=variant,
        dataset_split="validation",
        doc_to_text=_ctx,
        doc_to_choices=_choices,
        doc_to_label=_label,
    )


TASKS: dict[str, Callable[[], TaskSpec]] = {
    "piqa": piqa_spec,
    "hellaswag": hellaswag_spec,
    "arc-easy": lambda: arc_spec("ARC-Easy"),
    "arc-challenge": lambda: arc_spec("ARC-Challenge"),
}


# -----------------------------------------------------------------------
# Server client
# -----------------------------------------------------------------------

class ServerClient:
    def __init__(self, base_url: str, timeout: int = 300, max_workers: int = 1):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_workers = max_workers
        self._force_bias = 100.0

    def _post(self, path: str, payload: dict) -> dict:
        r = requests.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        data = self._post("/tokenize", {
            "content": text,
            "add_special": add_special,
            "parse_special": True,
        })
        return data.get("tokens", [])

    # --- Scoring methods ---

    def score(self, context_tokens: list[int], continuation_tokens: list[int]) -> tuple[float, bool]:
        """Score using /score endpoint (fast, requires patched server)."""
        if not context_tokens or not continuation_tokens:
            return 0.0, True
        data = self._post("/score", {
            "context": context_tokens[-2048:],
            "continuation": continuation_tokens,
            "cache_prompt": False,
        })
        return float(data["logprob"]), bool(data["is_greedy"])

    def score_forced(self, context_tokens: list[int], continuation_tokens: list[int]) -> tuple[float, bool]:
        """Score using forced-token method (slow, stock llama.cpp)."""
        if not continuation_tokens:
            return 0.0, True
        total = 0.0
        greedy = True
        prefix = list(context_tokens[-2048:])
        for target in continuation_tokens:
            payload = {
                "prompt": prefix,
                "n_predict": 1,
                "temperature": 0,
                "n_probs": 1,
                "cache_prompt": False,
                "logit_bias": {str(target): self._force_bias},
            }
            data = self._post("/completion", payload)
            probs = data.get("completion_probabilities") or []
            if not probs:
                raise RuntimeError(f"No completion_probabilities in response: {data}")
            token_info = probs[0]
            sampled_id = token_info.get("id")
            if sampled_id != target:
                raise RuntimeError(
                    f"Forced token mismatch: expected {target}, got {sampled_id}"
                )
            total += float(token_info["logprob"])
            top = token_info.get("top_logprobs") or []
            is_g = bool(top and top[0].get("id") == target)
            greedy = greedy and is_g
            prefix.append(target)
        return total, greedy

    def score_multi(self, context_tokens: list[int], continuation_tokens_list: list[list[int]]) -> list[tuple[float, bool]]:
        """Score multiple continuations against the same context in one request."""
        if not context_tokens or not continuation_tokens_list:
            return [(0.0, True)] * len(continuation_tokens_list)
        data = self._post("/score_multi", {
            "context": context_tokens[-2048:],
            "continuations": continuation_tokens_list,
            "cache_prompt": False,
        })
        results = []
        for r in data["results"]:
            results.append((float(r["logprob"]), bool(r["is_greedy"])))
        return results

    def score_choice(self, mode: str, context_tokens: list[int], continuation_tokens: list[int]) -> tuple[float, bool]:
        if mode == "score":
            return self.score(context_tokens, continuation_tokens)
        else:
            return self.score_forced(context_tokens, continuation_tokens)


# -----------------------------------------------------------------------
# Benchmark runner
# -----------------------------------------------------------------------

def run_benchmark(
    client: ServerClient,
    task: TaskSpec,
    mode: str,
    limit: int = 0,
) -> dict:
    from datasets import load_dataset

    print(f"Loading {task.name} ({task.dataset_path})...")
    ds = load_dataset(task.dataset_path, name=task.dataset_config, split=task.dataset_split)
    n = len(ds) if limit == 0 else min(limit, len(ds))
    print(f"  {n} samples, mode={mode}")

    # Pre-tokenize contexts and choices
    samples = []
    for i in range(n):
        d = ds[i]
        context = task.doc_to_text(d)
        choices = task.doc_to_choices(d)
        label = task.doc_to_label(d)
        ctx_tokens = client.tokenize(context, add_special=True)
        samples.append((ctx_tokens, choices, label, context))

    # Score all choices
    print(f"\nScoring {n * len(samples[0][1])} continuations...")
    results: list[Optional[dict]] = [None] * n
    total_choices = sum(len(s[1]) for s in samples)

    def _score_one(sample_idx: int, ctx_tokens, choices, label, context):
        choice_results = []
        if mode == "score_multi":
            # Batch all choices into a single /score_multi request
            cont_tokens_list = [client.tokenize(" " + ct) for ct in choices]
            scores = client.score_multi(ctx_tokens, cont_tokens_list)
            for idx, choice_text in enumerate(choices):
                logprob, is_greedy = scores[idx]
                byte_len = len(choice_text.encode("utf-8"))
                choice_results.append({
                    "logprob": logprob,
                    "bytes": byte_len,
                    "is_greedy": is_greedy,
                })
        else:
            for choice_text in choices:
                # Prepend a space to the continuation (lm-eval convention)
                cont_tokens = client.tokenize(" " + choice_text)
                logprob, is_greedy = client.score_choice(mode, ctx_tokens, cont_tokens)
                byte_len = len(choice_text.encode("utf-8"))
                choice_results.append({
                    "logprob": logprob,
                    "bytes": byte_len,
                    "is_greedy": is_greedy,
                })
        return {
            "sample_idx": sample_idx,
            "choices": choice_results,
            "label": label,
        }

    if client.max_workers <= 1:
        pbar = tqdm(total=n, desc=task.name)
        for i, (ctx_tokens, choices, label, context) in enumerate(samples):
            results[i] = _score_one(i, ctx_tokens, choices, label, context)
            pbar.update(1)
        pbar.close()
    else:
        with ThreadPoolExecutor(max_workers=client.max_workers) as pool:
            futures = {}
            for i, (ctx_tokens, choices, label, context) in enumerate(samples):
                f = pool.submit(_score_one, i, ctx_tokens, choices, label, context)
                futures[f] = i
            pbar = tqdm(total=n, desc=task.name)
            for f in as_completed(futures):
                idx = futures[f]
                results[idx] = f.result()
                pbar.update(1)
            pbar.close()

    # Compute metrics
    correct_acc = 0
    correct_acc_norm = 0
    valid = 0
    for r in results:
        if r is None:
            continue
        valid += 1
        lps = [(c["logprob"], c["bytes"]) for c in r["choices"]]
        # acc: higher raw logprob
        pred = max(range(len(lps)), key=lambda i: lps[i][0])
        if pred == r["label"]:
            correct_acc += 1
        # acc_norm: higher byte-normalized logprob
        pred_norm = max(range(len(lps)), key=lambda i: lps[i][0] / max(lps[i][1], 1))
        if pred_norm == r["label"]:
            correct_acc_norm += 1

    metrics = {
        "acc": correct_acc / valid if valid else 0.0,
        "acc_norm": correct_acc_norm / valid if valid else 0.0,
        "n_samples": valid,
    }

    return {
        "task": task.name,
        "mode": mode,
        "metrics": metrics,
        "results": results,
    }


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Tiny llama.cpp benchmark runner")
    parser.add_argument("--url", default="http://127.0.0.1:8010", help="Server URL")
    parser.add_argument("--task", required=True, choices=list(TASKS.keys()), help="Task to run")
    parser.add_argument("--mode", default="score", choices=["score", "score_multi", "forced"], help="Scoring mode")
    parser.add_argument("--limit", type=int, default=0, help="Limit samples (0 = full)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers")
    parser.add_argument("--output", default=None, help="Output JSON file")
    parser.add_argument("--timeout", type=int, default=300, help="Request timeout (s)")
    parser.add_argument("--split", default=None, help="Dataset split override (e.g. test, validation)")
    args = parser.parse_args()

    client = ServerClient(args.url, timeout=args.timeout, max_workers=args.workers)
    task = TASKS[args.task]()
    if args.split:
        task.dataset_split = args.split

    t0 = time.time()
    result = run_benchmark(client, task, args.mode, limit=args.limit)
    elapsed = time.time() - t0

    m = result["metrics"]
    print(f"\n{'='*50}")
    print(f"Task: {task.name} | Mode: {args.mode} | Samples: {m['n_samples']}")
    print(f"  acc:      {m['acc']:.6f}")
    print(f"  acc_norm: {m['acc_norm']:.6f}")
    print(f"  Time:     {elapsed:.1f}s")
    print(f"  Throughput: {m['n_samples']/elapsed:.1f} samples/s")
    print(f"{'='*50}")

    result["elapsed_s"] = elapsed
    out_file = args.output or f"results/{task.name}_{args.mode}_{int(time.time())}.json"
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to {out_file}")


if __name__ == "__main__":
    main()
