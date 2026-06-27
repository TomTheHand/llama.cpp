# Benchmark Project Status

Started fresh: 2026-06-24 (replaces prior lm-evaluation-harness approach)

## Goal

Standalone evaluation harness for llama.cpp, no lm-eval dependency.
Score multiple-choice tasks by evaluating context + continuation in a single decode pass.

## Repos

- **Server**: `D:\AI\llama.cpp-fork` (Tom's GitHub fork, stock upstream + uncommitted `/score` patches)
- **Build**: `D:\AI\llama.cpp-fork-build` (GCC/MSYS2 + Ninja, Vulkan, Release)
- **Harness**: `D:\AI\llama.cpp-fork\bench\bench.py`

## Build Notes

- Binary: `D:\AI\llama.cpp-fork-build\bin\llama-server.exe` (thin .exe, real code in DLLs)
- **Requires MSYS2 UCRT64 on PATH** (`D:\Utilities\msys64\ucrt64\bin`) — missing runtime DLLs otherwise cause silent `0xC0000139` crash
- `GGML_VK_DISABLE_COOPMAT=1` still required
- Build command: `cmake --build . --target llama-server` from build dir (Ninja)
- GPU: dual Vulkan — B60 (Vulkan0) + A750 (Vulkan1), both receive layers

## Server Changes (4 files, uncommitted)

- `server-task.h`: `SERVER_TASK_TYPE_SCORE` enum, `score_context_tokens` field, `server_task_result_score` struct, score added to `need_tokenization()` and `is_prompt_query()`
- `server-context.h`: `post_score` route handler field
- `server.cpp`: `/score` HTTP route registration
- `server-context.cpp`: `send_score()` implementation, score-aware logits marking in prompt processing, score task dispatch, HTTP handler accepting text or token arrays

## What Works

- `/score` with **text** context + text continuation ✓
- `/score` with **token-array** context + **single-token** continuation ✓
- Server is stable across repeated single-token requests
- Correct logprobs verified against manual checks

## What Crashes (Bug #1)

- `/score` with token-array context + **multi-token** continuation → server crashes instantly (connection forcibly closed, no log output)
- This makes bench.py completely non-functional — PIQA choices tokenize to multiple continuation tokens

### Reproduction

```python
# Works (1 continuation token)
requests.post(url + "/score", json={"context": [...], "continuation": [9079]})

# Crashes (2 continuation tokens)
requests.post(url + "/score", json={"context": [...], "continuation": [138, 50429]})
```

### Likely Cause (unconfirmed)

Server context is created with `n_outputs_max = 1` (from `server_n_outputs_max`: `n_parallel=1`, no speculative → 1 output per seq). The `/score` logits-marking code requests outputs at `n_cont_score` positions (one per continuation token). When `n_cont_score > 1`, this likely overflows the output buffer or trips an assertion inside `llama_decode` or output allocation.

Key line in `llama-context.cpp`:
```cpp
GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);
```

`n_outputs_max` for the decode would be 2 (two logits positions requested), but `cparams.n_outputs_max` is 1 → assert fires → crash.

### Potential Fix

Increase `n_outputs_max` for the context. Options:
1. Set it to `n_batch` globally (simple but may waste memory with large-vocab models like Gemma 262k)
2. Pass a score-specific `n_outputs_max` hint when creating the context

### Secondary Issue (Bug #2, not yet reached)

`send_score()` passes batch position indices directly to `llama_get_logits_ith(ctx, i)`, but this API expects **output indices** (0, 1, 2... counting only positions with logits enabled). Would need fixing after Bug #1 is resolved, but needs verification — the API semantics are confusing and I may have them wrong.

## Harness (bench.py)

Standalone Python script. Supports PIQA, HellaSwag, ARC-Easy, ARC-Challenge.
- `/score` mode (fast, requires patched server)
- `forced` mode (stock server, slow — one completion per continuation token)
- ThreadPoolExecutor for concurrent scoring
- Computes `acc` and `acc_norm` (byte-length normalized)
- Saves JSON results

### Python Env

Using `D:\AI\lm-evaluation-harness\.venv` (has `requests`, `tqdm`, `datasets`).

## Correctness Target

Gemma E2B PIQA: `acc=0.6273, acc_norm=0.6246` (from prior lm-eval runs, June 18 & 21).

## Next Steps

1. Fix Bug #1 (`n_outputs_max`) — rebuild — verify multi-token `/score` no longer crashes
2. Fix Bug #2 if real — verify logprob values match single-token path
3. Run bench.py PIQA `--limit 5` smoke test
4. Run full PIQA — check against correctness target
5. Commit
