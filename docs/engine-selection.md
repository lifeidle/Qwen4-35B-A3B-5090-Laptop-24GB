# Engine selection: what was tried and why llama.cpp won

Goal: run `Qwen4-35B-A3B UD-IQ4_XS` on an RTX 5090 Laptop 24 GB with an OpenAI-compatible API, using what was already on the machine if possible.

## 1. Strata — installed, but incompatible with this quant

Found at `D:\Strata`:

```text
app/engine/BUILD.json       version 0.1.55, source f-029-rel, CUDA 13.0
app/engine/strata.exe       276 MB, contains "qwen4exp" / "per_layer_token_embd" strings
app/strata-iq3_s.json       previous config for Qwen3.8-Flash-Next IQ3_S
```

Strata's tooling *does* know Qwen4: `tools/iq_pack.py --help` says `--compat-bf16` dequantizes small non-native projections "for ordinary Qwen4Exp GGUFs", and `tools/mtp_pack.py` references `qwen4exp`. So we built a pack from our shard 1:

```bash
D:\Strata\app\.venv\Scripts\python.exe D:\Strata\app\tools\iq_pack.py \
  --gguf "D:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --out "D:\Strata\Strata-data\packs\qwen4-iq4xs" \
  --compat-bf16
```

Output:

```text
tokenizer/: vocab 248320, merges 247587, pre qwen4
model shards: ...00001-of-00002.gguf, ...00002-of-00002.gguf
index.txt: 788 tensors, 344 served natively, arena 0.44 GiB
compat-bf16: 166 tensors, 0.37 GiB
```

A config `D:\Strata\app\strata-qwen4-iq4xs.json` was created with `--pack`, `--native shard1`, `--ple-gguf shard2`, `--expert-cache auto`, `--kv int8`, `--max-context 32768`, `--ple-io ram`. Starting via:

```bash
.venv\Scripts\python.exe serve\server.py --engine strata \
  --config "D:\Strata\app\strata-qwen4-iq4xs.json" --port 8082 --host 127.0.0.1
```

failed in both variants (with and without `--native`) with the same engine error:

```text
strata generate: native experts: expert geometry is not whole blocks
```

Interpretation: Strata's expert cache/native path expects contiguous whole-block expert blobs. Unsloth's *Dynamic* IQ4_XS quant stores experts with per-block dynamic metadata, so the geometry does not match. The generated pack is kept in `D:\Strata\Strata-data\packs\qwen4-iq4xs` for future Strata releases.

## 2. Basalt — engine present, converter absent

Found at `D:\Strata\basalt-win\basalt-v0.3.3-windows-x64`:

```text
bin/basalt.exe         141 MB, contains qwen4exp strings
bin/basalt-vision.exe  443 KB
bin/basalt-probe.exe
docs/model-file.md     describes: python3 tools/convert/convert.py --gguf ... --out MODEL.basalt
```

Basalt needs a `.basalt` pack (`BASALTMF` header, 64 KiB, sections aligned to 2 MiB). The Windows archive only ships `tools/model_file.py` and `tools/tokenizer.py`; **`tools/convert/convert.py` is not included**, so converting our 30 GB GGUF locally would require fetching the source tree and its Python dependencies. The existing `D:\models\Basalt\Qwen3.8-FN-UD-IQ3_XXS.basalt` (82 GB) is for the older model.

## 3. Bundled llama.cpp — too old

`~/.unsloth/llama.cpp/BUILD_INFO.txt`:

```text
llama.cpp version: b10840-mix-d5c17a0
variant: cuda13-newer
built at: 2026-09-08
```

Qwen4 support was merged in [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626) `model: qwen4` on **2026-12-03**. The September build cannot load `qwen4exp`.

## 4. Official llama.cpp nightly — chosen

- Stable `v1.1.0` was published 2026-11-26, also before Qwen4 → useless.
- Nightly `b12973` published 2026-12-03 23:47 UTC → post-merge.
- Downloaded Windows CUDA 13.5 binaries + cudart DLLs from the official GitHub release into `runtime/bin` (the driver reports CUDA UMD 13.4, so 13.5 runtime is a match).

This gives:

1. Working `qwen4exp` model loader.
2. Official `llama-server` with OpenAI-compatible `/v1/chat/completions`.
3. Required architecture flags: `--lazy-mode`, `-ot per_layer_token_embd=CPU`, `--moe-cache-mib`, `--spec-type draft-mtp`.
4. Jinja chat template support with reasoning-effort control.
5. Active upstream maintenance and a direct match with Unsloth's own Qwen4 guide.

The one downside versus Strata/Basalt is that the expert pool is llama.cpp's generic implementation rather than a hand-tuned MoE cache. Measured decode of 133–157 tok/s on a 24 GB laptop card is nevertheless strong, and the OpenAI-compatible API works out of the box.
