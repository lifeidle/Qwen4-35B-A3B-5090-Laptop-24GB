<div align="center">

# Qwen4-35B-A3B · RTX 5090 Laptop 24GB

**本地实测 / Local benchmark · GGUF · llama.cpp · OpenAI-compatible API**

[![auto language](https://img.shields.io/badge/auto%20language-zh%2Fen-0969da)](https://lifeidle.github.io/Qwen4-35B-A3B-5090-Laptop-24GB/) [![license](https://img.shields.io/badge/model-Apache--2.0-green)](https://huggingface.co/Qwen/Qwen4-35B-A3B) [![GPU](https://img.shields.io/badge/GPU-RTX%205090%20Laptop%2024GB-orange)](docs/quantization.md)

</div>

## 关键数据 / Key facts (at a glance)

| 项目 / Item | 结果 / Result |
|---|---|
| **模型 / Model** | `Qwen4-35B-A3B` · **UD-IQ4_XS** (Unsloth Dynamic GGUF, 2 shards, ~30 GB) |
| **引擎 / Engine** | **llama.cpp b12973** (nightly, Windows x64, CUDA 13.5) |
| **硬件 / Hardware** | RTX 5090 **Laptop 24GB** + 63.4 GiB RAM |
| **显存 / VRAM** | **20,960 / 24,463 MiB (85.7%)** |
| **提示词处理 / Prefill** | **3,391–4,033 tok/s** (2K–16K)，30K 时 **3,766 tok/s** |
| **解码 / Decode** | 短问答 **84–90 tok/s**；代码/推理 **133–157 tok/s** |
| **最佳成绩 / Best** | **157.3 tok/s**，611 tokens / 4.05 s（代码任务，`reasoning_high`） |
| **MTP 增益 / MTP gain** | **+22.5%**（148.6 vs 121.3 tok/s，同任务开启/关闭） |
| **并发 / Concurrency** | 1 / 2 / 4 请求 → **123 / 147 / 156 tok/s** 聚合 |
| **API** | `http://127.0.0.1:8082/v1`（OpenAI-compatible） |

> **语言 / Language**: [自动按浏览器语言切换 / auto-detect by browser language](https://lifeidle.github.io/Qwen4-35B-A3B-5090-Laptop-24GB/) · [中文完整版](README.zh-CN.md) · [Full English version](README.en.md)
>
> GitHub 的 README 是静态文件，无法真正读取浏览器语言；上面的 Pages 首页用 `navigator.language` 自动选择中文或英文。

---

## 图表 / Charts

**提示词越长，处理速度稳定在 3.4k–4.0k tok/s。**  
**Prefill stays at 3.4k–4.0k tok/s from 2K to 30K tokens.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/prefill-by-length.svg">
  <img src="assets/charts/prefill-by-length.svg" alt="Prefill scaling">
</picture>

**解码速度：代码/推理任务 133–157 tok/s，短句因输出太短而偏低。**  
**Decode: 133–157 tok/s on code/reasoning; short chat is lower because it emits very few tokens.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/decode-by-scenario.svg">
  <img src="assets/charts/decode-by-scenario.svg" alt="Decode by scenario">
</picture>

**量化选择：UD-IQ4_XS 在 20.5GB 权重下拿到 95.2% 精度，接近 BF16 的 95.3%。**  
**Quant choice: UD-IQ4_XS hits 95.2% at 20.5GB of weights, nearly BF16's 95.3%.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/quant-accuracy-vram.svg">
  <img src="assets/charts/quant-accuracy-vram.svg" alt="Quant accuracy vs VRAM">
</picture>

**与公开数据对比（硬件和测量方法不同，仅供参考）。**  
**Comparison with public numbers (different hardware/methods — indicative only).**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/public-benchmark-comparison.svg">
  <img src="assets/charts/public-benchmark-comparison.svg" alt="Public benchmark comparison">
</picture>

**MTP 推测解码带来 +22.5% 提升。** **MTP speculative decoding: +22.5%.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/mtp-on-off.svg">
  <img src="assets/charts/mtp-on-off.svg" alt="MTP on/off">
</picture>

**并发提升总吞吐，但单请求变慢。** **Batching raises aggregate throughput but slows each request.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/concurrency.svg">
  <img src="assets/charts/concurrency.svg" alt="Concurrency">
</picture>

**显存分配。** **VRAM budget.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/vram-budget.svg">
  <img src="assets/charts/vram-budget.svg" alt="VRAM budget">
</picture>

**引擎选型。** **Engine selection.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/dark/engine-decision.svg">
  <img src="assets/charts/engine-decision.svg" alt="Engine decision">
</picture>

---

## 中文速览 / Quick look (EN)

**中文**：24GB 笔记本 5090 上跑 Qwen4 的关键不是把 30GB 全塞进显存，而是把 20B 的 engram/PLE 查表留在内存。选 UD-IQ4_XS 是因为它是官方推荐的 24GB 量化档：权重约 20.5GB、精度 95.2% 接近 BF16，而且自带 MTP 草稿头。Strata 打好的包因为动态量化专家不对齐而启动失败，Basalt 的 Windows 包没带转换工具，本地旧版 llama.cpp 不支持 qwen4exp，所以最终用官方 nightly b12973。实测显存 20.96GiB，代码任务最高 157 tok/s，30K 提示词处理 3,766 tok/s。

**EN**: The trick on a 24GB laptop 5090 is not to fit all 30GB into VRAM — it is to keep the 20B engram/PLE lookup table in host RAM. UD-IQ4_XS is the recommended 24GB quant: ~20.5GB of weights, 95.2% accuracy vs 95.3% BF16, and an embedded MTP draft head. Strata rejected this dynamic quant's expert geometry, Basalt's Windows archive lacks the GGUF converter, and the bundled llama.cpp was too old, so official nightly b12973 was used. Measured: 20.96GiB VRAM, up to 157 tok/s decode on code, and 3,766 tok/s prefill at 30K tokens.

---

## 文档 / Full documents

- [中文完整版 README](README.zh-CN.md) — 选型、参数、全部成绩、局限
- [Full English README](README.en.md) — selection, flags, all results, caveats
- [量化选型细节](docs/quantization.md) / [Quantization details](docs/quantization.md)
- [引擎选型细节](docs/engine-selection.md) / [Engine selection details](docs/engine-selection.md)
- [基准方法与原始数据](docs/benchmarks.md) / [Benchmark methodology](docs/benchmarks.md)
- [常见问题 FAQ（中英双语）](docs/faq.md)
- [一键启动脚本](scripts/start-qwen4-24g.bat) · [测试脚本](benchmarks/run_bench.py) · [原始数据](benchmarks/results.json)

## 搜索关键词 / Search phrases

方便通过 GitHub 搜索或搜索引擎找到本仓库的常见查询：

- `Qwen4-35B-A3B 24GB 显存 本地部署`
- `Qwen4 UD-IQ4_XS llama.cpp 速度 测试`
- `Qwen4-35B-A3B GGUF RTX 5090 tokens per second`
- `Qwen4 UD-IQ4_XS vs UD-Q4_K_XL 精度 对比`
- `Qwen4 engram PLE 显存优化`
- `llama-server draft-mtp speculative decoding benchmark`
- `Qwen4 OpenAI API 本地部署`
- `24GB VRAM local LLM Qwen4 benchmark`

## 复现 / Reproduce

双击 `scripts/start-qwen4-24g.bat`，打开 `http://127.0.0.1:8082`，或运行 `python benchmarks/run_bench.py` 重新测试。

Double-click `scripts/start-qwen4-24g.bat`, open `http://127.0.0.1:8082`, or run `python benchmarks/run_bench.py` to reproduce the measurements.
