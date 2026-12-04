# FAQ / 常见问题

## Q1. 24GB 显卡真的能跑 Qwen4-35B-A3B 吗？ / Can a 24GB GPU really run it?

**中文**：能。关键是不要把所有 30GB 都放进显存。用 `UD-IQ4_XS`，把第二个分片（约 11.5GB 的 engram/PLE 表）通过 `-ot per_layer_token_embd=CPU --lazy-mode on` 放到主机内存，权重+MTP+Q8 KV 只占约 20.96 GiB 显存。

**EN**: Yes. Do not load all 30GB into VRAM. Use `UD-IQ4_XS` and keep the second shard (~11.5GB engram/PLE table) in host RAM with `-ot per_layer_token_embd=CPU --lazy-mode on`. Weights + MTP + Q8 KV used ~20.96 GiB.

## Q2. 为什么不用 Ollama？ / Why not Ollama?

**中文**：Qwen4 是 2026-12-03 才发布的全新 `qwen4exp` 架构，需要包含 PR #33626 的 llama.cpp；模型卡链接的 Ollama 页面当时还是 404。直接用 llama.cpp 能第一时间拿到 engram/MTP 相关参数，也省掉模型转换。

**EN**: Qwen4 is a brand-new `qwen4exp` architecture (2026-12-03) that needs llama.cpp with PR #33626. The Ollama library page linked from the model card was still 404 at that time. llama.cpp gives immediate access to engram/MTP flags with no model conversion.

## Q3. Strata 和 Basalt 为什么不行？ / Why not Strata or Basalt?

**中文**：Strata 0.1.55 能生成 Qwen4 pack，但引擎报 `expert geometry is not whole blocks`——它的原生专家路径要求整块专家，UD-IQ4_XS 是动态量化。Basalt 的 Windows 包没带 `tools/convert/convert.py`，无法本地把 GGUF 转成 `.basalt`。详见 [engine-selection.md](engine-selection.md)。

**EN**: Strata 0.1.55 builds a pack but rejects dynamic quant experts (`expert geometry is not whole blocks`). Basalt's Windows archive lacks `tools/convert/convert.py`, so the GGUF cannot be converted locally. See [engine-selection.md](engine-selection.md).

## Q4. engram / PLE 是什么？ / What is the engram / PLE table?

**中文**：一个约 20B 参数的 n-gram 查表层，放在第 2 个 GGUF 分片里。每个 token 只读 16 行，因此可以留在 SSD/内存，不必进显存。Unsloth 叫它 engram，Hugging Face 叫它 PLE。

**EN**: A ~20B-parameter n-gram lookup table in shard 2. Each token reads only 16 rows, so it can stay on SSD/RAM instead of VRAM. Unsloth calls it engram; Hugging Face calls it PLE.

## Q5. MTP 怎么开？ / How to enable MTP?

**中文**：GGUF 分片 1 里已经打包了草稿头，加：
`--spec-type draft-mtp --spec-draft-n-max 1`
实测同一代码任务 148.6 vs 121.3 tok/s（+22.5%）。关闭时用 `--spec-type none`，会看到 `blk.40.*` 未使用的提示，正常。

**EN**: The draft head is already packed in shard 1. Add `--spec-type draft-mtp --spec-draft-n-max 1`. Measured +22.5% (148.6 vs 121.3 tok/s) on a code task. With `--spec-type none`, unused `blk.40.*` warnings are expected.

## Q6. 上下文能开多大？ / How large can the context be?

**中文**：模型原生 1,048,576 tokens，但 24GB 显卡承载不了完整 KV。我们用 `-c 32768` + Q8 KV，实测 30K 提示词正常。更长上下文可用 `--cache-type-k/q4_0` 或 KV offload。

**EN**: Native context is 1,048,576, but a 24GB card cannot hold the full KV cache. We used `-c 32768` with Q8 KV and verified 30K prompts. For longer context try `--cache-type-k/q4_0` or KV offload.

## Q7. 显存还不够怎么办？ / What if I run out of VRAM?

**中文**：依次尝试：降低 `-c`；把 `--cache-type-k/q8_0 --cache-type-v/q8_0` 换成 `q4_0`；确认 engram 在 CPU 而不是 GPU；最难的情形换更低量化（UD-IQ3_XXS，约 17.2GB 权重）。

**EN**: In order: lower `-c`; switch KV to `q4_0`; confirm the engram tensor is on CPU; as a last resort use a smaller quant (UD-IQ3_XXS, ~17.2GB weights).

## Q8. 怎么接入 OpenAI 客户端？ / How to use an OpenAI client?

**中文**：`base_url = http://127.0.0.1:8082/v1`，API key 随便填，model 名字随便填（服务端只有一个模型）。Chat UI 在 `http://127.0.0.1:8082`。

**EN**: Set `base_url` to `http://127.0.0.1:8082/v1`, use any API key and any model name (only one model is served). Chat UI: `http://127.0.0.1:8082`.

## Q9. 怎么关闭思考模式？ / How to turn thinking off?

**中文**：在请求 JSON **顶层**加 `"reasoning_effort": "off"`。放进 `chat_template_kwargs` 可能触发 Unsloth 指南提到的 "Conflicting thinking settings" HTTP 500。非思考采样建议 temperature 0.7 / top_p 0.8 / presence_penalty 1.5。

**EN**: Put `"reasoning_effort": "off"` at the **top level** of the request JSON. Putting it inside `chat_template_kwargs` can cause the "Conflicting thinking settings" HTTP 500. For non-thinking, use temperature 0.7 / top_p 0.8 / presence_penalty 1.5.

## Q10. 能看图吗？ / Does it support images?

**中文**：可以，但需要另外下载 `mmproj-BF16.gguf` 并用 `--mmproj` 指定。本次没有下载视觉投影，所以没测。UD-IQ4_XS 是官方推荐支持图片输入的最低量化。

**EN**: Yes, but you must download `mmproj-BF16.gguf` separately and pass `--mmproj`. We did not test vision here. UD-IQ4_XS is the smallest quant Unsloth recommends for image input.

## Q11. 精度损失大吗？ / How much quality is lost?

**中文**：Unsloth 300 题评测：UD-IQ4_XS 95.2%，BF16 95.3%，UD-Q4_K_XL 95.0%。1 个百分点以内基本是噪声。详见 [quantization.md](quantization.md)。

**EN**: Unsloth's 300-question eval: UD-IQ4_XS 95.2%, BF16 95.3%, UD-Q4_K_XL 95.0%. Differences under ~1 point are noise. See [quantization.md](quantization.md).

## Q12. 怎么复现这些速度？ / How to reproduce the speeds?

**中文**：双击 `scripts/start-qwen4-24g.bat`，然后 `python benchmarks/run_bench.py`。原始数据在 `benchmarks/results.json`，图表可用 `python tools/generate_charts.py` 重建。

**EN**: Double-click `scripts/start-qwen4-24g.bat`, then run `python benchmarks/run_bench.py`. Raw data is in `benchmarks/results.json`; charts can be rebuilt with `python tools/generate_charts.py`.
