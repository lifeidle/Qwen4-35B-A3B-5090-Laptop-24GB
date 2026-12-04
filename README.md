# Qwen4-35B-A3B on RTX 5090 Laptop 24GB — GGUF quantization, llama.cpp benchmark, local OpenAI API

> 中文：这是一份完整的本地部署记录：在 **RTX 5090 Laptop 24GB + 63GB RAM** 上运行 **Qwen4-35B-A3B UD-IQ4_XS GGUF**，用 **llama.cpp b12973 CUDA 13.5** 驱动，附带全部实测速度、显存占用、量化/引擎选型理由和一键启动脚本。

**SEO / search keywords:** Qwen4, Qwen4-35B-A3B, qwen4exp, UD-IQ4_XS, Unsloth Dynamic GGUF, GGUF, llama.cpp, llama-server, RTX 5090 Laptop, 24GB VRAM, local LLM, offline inference, OpenAI compatible API, MTP speculative decoding, engram / PLE table, MoE 256 experts, quantization benchmark, tokens per second, Chinese LLM, coding agent.

---

## TL;DR

| Item | Value |
|---|---|
| Model | `unsloth/Qwen4-35B-A3B-GGUF` → `UD-IQ4_XS` (2 shards, ~30 GB on disk) |
| GPU | NVIDIA GeForce RTX 5090 Laptop, **24,463 MiB** VRAM |
| RAM | 63.4 GiB system memory |
| Runtime | llama.cpp **b12973** (nightly, 2026-12-04), Windows x64 CUDA 13.5 |
| API | `http://127.0.0.1:8082/v1` (OpenAI-compatible) |
| VRAM used | **20,960 MiB / 24,463 MiB (85.7%)** |
| Prompt processing | **3,390–4,033 tok/s** (2K–16K prompt), **3,766 tok/s** at 30K |
| Decode (short chat) | **84–90 tok/s** |
| Decode (code / reasoning) | **133–157 tok/s** with MTP, ~121 tok/s without MTP |
| Concurrency | 1 / 2 / 4 parallel requests → **123 / 147 / 156 tok/s aggregate** |
| Context tested | 2K, 8K, 16K, 30K tokens (32K configured) |

**Best result observed:** `reasoning_high` on a code-generation task: **157.3 tok/s** decode, 611 completion tokens in 4.05 s.

---

## 1. Hardware & environment

```text
GPU   NVIDIA GeForce RTX 5090 Laptop, 24463 MiB, driver 617.42, CUDA UMD 13.4
RAM   63.4 GiB
OS    Windows 11 (x64)
Disk  D: model volume, C: workspace; both SSD
```

The model files live in:

```text
D:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\
  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   20 GiB
  Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf   11 GiB
```

GGUF header (parsed locally): `general.architecture = qwen4exp`, 911 tensors, 41 blocks, 256 experts / 8 routed, `nextn_predict_layers = 1` (the MTP drafter is packed into shard 1), `context_length = 1048576`, PLE/engram in the second shard.

---

## 2. Why this quantization (`UD-IQ4_XS`)

Qwen4-35B-A3B is not a normal 35B model. Besides 35B MoE weights (3B active per token) it carries a **~20B n-gram embedding table (Unsloth calls it engram / PLE)** and a **~2B MTP draft head**. The Enormous table dominates download size but can stay in RAM or on SSD, so the real VRAM question is the non-engram weight size.

| Quant | Download | Weights with engram offloaded | Unsloth eval accuracy* | Fits 24 GB? |
|---|---:|---:|---:|---|
| UD-IQ3_XXS (3-bit) | 28.7 GB | 17.2 GB | 94.8% | yes, lower quality |
| **UD-IQ4_XS (4-bit)** | **32.0 GB** | **20.5 GB** | **95.2%** | **yes — chosen** |
| UD-Q4_K_XL (4-bit) | 36.2 GB | 24.7 GB | 95.0% | too tight on 24 GB |
| UD-Q6_K / Q8_K_XL | 51–62 GB | 29–40 GB | 95.3% / 94.8% | no |

\* Unsloth's 300-question internal eval; BF16 reference is 95.3%. Differences within ~1 point are noise.

Reasons for choosing `UD-IQ4_XS`:

1. **It is the quant Unsloth officially recommends for 24 GB devices** (RTX 4090 / 5090 laptop class), with ~20.5 GB of weights once the engram table is kept out of VRAM. Our measured steady-state VRAM was 20.96 GiB — matches the estimate.
2. **Quality loss is essentially nil**: 95.2% vs 95.3% BF16 in Unsloth's eval, and it is the minimum quant Unsloth recommends when using image input (vision projector not downloaded in this setup).
3. **The engram is separable.** The second shard is the PLE table; with `-ot per_layer_token_embd=CPU --lazy-mode on` it stays in host RAM and is read on demand. With 63 GB RAM this is cheap, and it keeps VRAM for the MoE experts and KV cache.
4. **MTP head is included in shard 1**, so speculative decoding needs no extra model download.

See [`docs/quantization.md`](docs/quantization.md) for the full reasoning.

---

## 3. Why llama.cpp (and why not Strata / Basalt)

The machine already had several engines installed:

| Engine | Found at | Result |
|---|---|---|
| Strata | `D:\Strata`, engine v0.1.55 (CUDA 13) | **Incompatible.** Its tools generated a Qwen4 pack (`iq_pack.py --gguf shard1 --compat-bf16`), but the engine aborts with `native experts: expert geometry is not whole blocks`. Strata's native expert path assumes whole-block experts; Unsloth's *Dynamic* IQ4_XS quant stores experts with per-block dynamic metadata. |
| Basalt | `D:\Strata\basalt-win\basalt-v0.3.3-windows-x64` | Windows archive ships the engine but **not** `tools/convert/convert.py`, so a `.basalt` pack cannot be built locally without fetching the source toolchain. |
| Unsloth bundled llama.cpp | `~/.unsloth/llama.cpp`, build `b10840-mix-d5c17a0` (2026-09) | Too old: Qwen4 support landed in llama.cpp PR #33626 on 2026-12-03. |
| **Official llama.cpp b12973** | Downloaded to `runtime/bin` | **Works.** First nightly after the Qwen4 merge, Windows CUDA 13.5 build, official Unsloth guide uses llama.cpp for Qwen4. |

Additional reasons:

- Official **OpenAI-compatible HTTP server** (`llama-server`) — usable by chat UIs, coding agents, and scripts without adapters.
- First-class flags for exactly this architecture: `--lazy-mode`, `-ot per_layer_token_embd=CPU`, `--spec-type draft-mtp`, `--moe-cache-mib`, Q8 KV cache.
- Latest release `v1.1.0` predates Qwen4 (2026-11-26), so a **nightly** is required. We used `b12973` (2026-12-03 23:47 UTC), built after PR #33626 `model: qwen4`.
- CUDA 13.5 build matches the driver's CUDA 13.4 UMD; CUDA 12.4 build would also work.

See [`docs/engine-selection.md`](docs/engine-selection.md) for the full log and the exact failed commands.

---

## 4. Quick start

Double-click [`scripts/start-qwen4-24g.bat`](scripts/start-qwen4-24g.bat), then open:

- Chat UI: <http://127.0.0.1:8082>
- API: `http://127.0.0.1:8082/v1`

Example request:

```bash
curl http://127.0.0.1:8082/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"用中文解释一下 MoE 模型"}],"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"reasoning_effort":"low"}'
```

Exact launch command:

```bat
llama-server.exe ^
  -m "D:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ^
  -ngl 999 -fa on --jinja -c 32768 ^
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --spec-type draft-mtp --spec-draft-n-max 1 ^
  --host 127.0.0.1 --port 8082
```

| Flag | Why |
|---|---|
| `-ngl 999` | Offload all 40 transformer layers + MTP layer to GPU. |
| `-fa on` | Flash attention; lower KV scratch memory. |
| `--jinja` | Use the GGUF's embedded chat template (thinking / tool-call aware). |
| `-c 32768` | 32K context — comfortable on 24 GB with Q8 KV; full 1M is not realistic here. |
| `--load-mode mmap --lazy-mode on` | Do not eagerly materialize the huge engram table. |
| `-ot per_layer_token_embd=CPU` | Keep the ~11.5 GB PLE/engram tensor in host RAM instead of VRAM. |
| `--cache-type-k/q8_0` | 8-bit KV cache: halves KV VRAM with negligible quality loss. |
| `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` | Qwen4 official *thinking-mode* sampling defaults. |
| `--spec-type draft-mtp --spec-draft-n-max 1` | Use the embedded 2B MTP head; depth 1 is conservative for a 24 GB card. |
| `--host 127.0.0.1` | Local-only server; no API key needed. |

---

## 5. Benchmarks

Full raw data: [`benchmarks/results.json`](benchmarks/results.json), reproducible script: [`benchmarks/run_bench.py`](benchmarks/run_bench.py). All numbers come from `llama-server`'s own `timings` object; wall time was checked with Python and VRAM with `nvidia-smi`. Single run per scenario (not averaged).

### 5.1 Short chat

| Scenario | Prompt tok | Completion tok | Prompt tok/s | Decode tok/s | Wall |
|---|---:|---:|---:|---:|---:|
| Cold first request | 38 | 99 | 126.6 | 89.8 | 1.43 s |
| Warm, cached prefix (26 tok) | 30 | 31 | 50.6 | 84.2 | 0.50 s |

The very first prompt is slower because the PLE/engram rows are read for the first time; subsequent requests are fast.

### 5.2 Prompt-length scaling (prefill)

| Prompt tokens | Prompt tok/s | Completion tok | Decode tok/s | Wall |
|---:|---:|---:|---:|---:|
| 2,127 | 3,390.8 | 127 | 112.9 | 1.81 s |
| 8,275 | 4,032.7 | 14 | 79.5 | 2.29 s |
| 16,438 | 4,008.7 | 128 | 90.9 | 5.62 s |
| 30,059 | 3,765.7 | 128 | 96.3 | 9.55 s |

Prefill stays around **3.4k–4.0k tokens/s** from 2K to 30K — excellent for long documents. Decode numbers in this table depend on how many tokens the model chose to emit and are not a pure decode benchmark.

### 5.3 Reasoning effort (same code question)

`写一个 Python 函数 judge_prime(n) 判断质数，并给出时间复杂度。直接给代码。`

| `reasoning_effort` | Completion tok | Decode tok/s | Wall | Observation |
|---|---:|---:|---:|---|
| `off` | 345 | 133.4 | 2.88 s | Direct answer |
| `low` | 398 | 148.6 | 2.89 s | Short internal reasoning |
| `high` | 611 | 157.3 | 4.05 s | Longer reasoning, best code (6k±1 optimization) |

Decode throughput is stable at **133–157 tok/s**; higher effort mainly increases token count, not latency per token. Note: sending `reasoning_effort` as a **top-level** field avoids the "Conflicting thinking settings" HTTP 500 described in the Unsloth guide.

### 5.4 Concurrency

Each request asks for a ~150-character Chinese essay with `max_tokens=192`, `reasoning_effort=off`.

| Parallel requests | Total output tok | Aggregate tok/s | Per-request tok/s | Wall |
|---:|---:|---:|---|---:|
| 1 | 158 | 122.7 | 139.6 | 1.29 s |
| 2 | 283 | 146.5 | 99.0 / 90.6 | 1.93 s |
| 4 | 444 | 156.3 | 57.4 / 30.7 / 65.4 / 67.5 | 2.84 s |

Batching improves total throughput by ~27% but trades away per-request latency. The server starts with `n_slots = 4`.

### 5.5 MTP on vs off

| Scenario | MTP on (`draft-mtp`, depth 1) | MTP off (`spec-type none`) | Gain |
|---|---:|---:|---:|
| Code task, `reasoning_effort=low` | **148.6 tok/s** | 121.3 tok/s | **+22.5%** |
| Very short Chinese sentence | 84.2 tok/s | 94.5 tok/s | noisy (31–92 output tokens) |

On the code task, draft acceptance was 193 / 204 (~95%) with MTP on. Unsloth reports ~1.3× at depth 2 on a 32 GB RTX 5090; depth 1 was chosen here for VRAM safety. With `--spec-type none`, llama.cpp logs `unused tensor blk.40.*` warnings because the packed MTP layer is then ignored — normal.

### 5.6 VRAM

| Point in benchmark | VRAM used |
|---|---:|
| After short chat | 20,960 MiB |
| After 2K / 8K / 16K / 30K prompts | 20,960 MiB |
| After 1 / 2 / 4 concurrent requests | 20,960 MiB |
| Capacity | 24,463 MiB (85.7% used) |

Q8 KV keeps the 32K context nearly free in VRAM terms; there is ~3.4 GiB headroom.

---

## 6. Quality observations

- Chinese chat, bilingual explanation, and code generation all produced coherent, correct answers. The `judge_prime` outputs used trial division with `6k±1` skipping and correctly reported `O(√n)` / `O(1)`.
- The model follows `reasoning_effort` correctly: `off` answers immediately, `low`/`high` prepend a short `<think>` block, and `high` produced the most optimized implementation.
- Long-context prompts (30K) were answered correctly with the expected "prefill = bandwidth bound, decode = latency bound" conclusion — no repetition collapse or context confusion.
- No vision test was run: `mmproj-BF16.gguf` is optional and not present in the model folder. `UD-IQ4_XS` is the minimum quant Unsloth recommends for image input, so adding the projector later is viable.

---

## 7. Limitations & caveats

1. Only up to 30K tokens were benchmarked even though the native context is 1,048,576; a 24 GB card cannot hold a 1M KV cache. Use `--cache-type-k/q4_0` and KV offload if you need much longer context.
2. Numbers are single runs on one machine, with `n_threads=24`; expect ±5–10% variance.
3. The server is launched without `--api-key` and binds to `127.0.0.1`. Do not expose it to a public network without adding a key.
4. MTP depth 2 may be faster than the tested depth 1, but was not used to preserve VRAM headroom.
5. Strata/Basalt are tracked for future compatibility; see `docs/engine-selection.md`.

---

## 8. Repository layout

```text
README.md                          this file
docs/quantization.md               why UD-IQ4_XS, quant table, engram/MTP details
docs/engine-selection.md           Strata / Basalt / llama.cpp evaluation, exact errors
docs/benchmarks.md                 full benchmark methodology and raw tables
benchmarks/run_bench.py            reproducible benchmark script
benchmarks/results.json            raw results from this run
scripts/start-qwen4-24g.bat        one-click Windows launcher
```

## 9. Credits

- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) and [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- Runtime: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), nightly `b12973`.
- Official guide: [Unsloth — Qwen4 35B-A3B: How to Run Locally](https://unsloth.ai/docs/models/qwen4).
