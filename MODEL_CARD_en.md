# Model Card: `lince-ime-models`

[中文](MODEL_CARD.md) | **English**

Lightweight, non-LLM neural cross-encoder rerankers for Chinese IME (e.g., Rime / Android) candidate reranking, fine-tuned via listwise distillation on zero-leakage public corpora and quantized to INT8 ONNX with pruned single-character vocabularies.

> The first part of this card describes the stable cross-encoder bundles still supplied by the [v1.0.0 Release](https://github.com/LIPiston/lince-ime-models/releases/tag/v1.0.0). The v2 character GRU is a separate experimental model family with reusable training tools; see below.

## Model Variants

| Model ID | Base Model | License | Quantization | Vocab | Bundle Size | `model.onnx` Size |
| --- | --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15` ★ | `BAAI/bge-small-zh-v1.5` | MIT | `INT8-full` (MatMul + Gemm + Gather) | `21,128 -> 5,483` | `13,557,120` B (12.93 MB) | `16,025,051` B |
| `minirbt-h256` ★ | `hfl/minirbt-h256` | Apache-2.0 | `INT8` (MatMul + Gemm) | `21,128 -> 5,483` | `10,140,456` B (9.67 MB) | `11,251,564` B |
| `minirbt-h288` | `hfl/minirbt-h288` | Apache-2.0 | `INT8-full` (MatMul + Gemm + Gather) | `21,128 -> 5,483` | `6,816,663` B (6.50 MB) | `8,111,503` B |
| `hfl-rbt3` | `hfl/rbt3` | Apache-2.0 | `INT8-full` (MatMul + Gemm + Gather) | `21,128 -> 5,483` | `22,360,832` B (21.32 MB) | `26,201,294` B |

Exact SHA-256 digests are recorded in [models/manifest.json](models/manifest.json).

## Intended Use

- On-device **same-length homophone candidate reranking** over the top-K candidates produced by a Chinese IME engine (e.g. `librime`).
- Designed as an optional downloadable add-on, optionally layered after a fast static `LCP1` exact-pair table.
- Strictly **not** a generative model / LLM and does not send user text over the network.

## Training Data & Zero-Leakage Protocol

Strictly uses training/development splits only (zero test/val/acceptance leakage):

1. **AISHELL-1 custom speaker pool** (historical local name dev, not the official dev split; OpenSLR SLR33, Apache-2.0): excludes acceptance speakers where `sha256(speaker)%100 < 20`.
2. **KdConv `train`** (`film`, `music`, `travel` `train.json`, Apache-2.0).
3. **CrossWOZ `train`** (`train.json`, Apache-2.0).
4. **Internal `train-tune` split**: deterministic 5% slice strictly inside the training pool (`sha256("neural-tune:" + source_group)%100 < 5`) used for early stopping and checkpoint selection.
5. **Total distillation groups**: `184,527` empirical homophone groups + `150,000` soft-labeled groups scored offline on desktop GPU by `Qwen/Qwen2.5-1.5B` (Apache-2.0; offline teacher only, not distributed).
6. **Vocabulary pruning**: keeps special tokens, printable ASCII, common Chinese punctuation, and single characters appearing in `rime/rime-lince` `cn_dicts/{base,ext}.dict.yaml` (`21,128 -> 5,483`).

## Evaluation Results

### Accuracy — 900 Real `librime` Top-5 Cases

Composed of `AISHELL-1` (300) + `KdConv+CrossWOZ test` (300) + `KdConv-dev+CrossWOZ-val` (300). Theoretical Top-5 ceiling: `894/900`.

| Configuration | Top-1 Accuracy | Delta vs Previous Layer |
| --- | --- | --- |
| Baseline Rime | `704/900` (`78.22%`) | — |
| Static `LCP1` | `802/900` (`89.11%`) | `+98/-0` vs Baseline |
| `LCP1` + `bge-small-zh-v15` (`m>=1.0`) | `843/900` (`93.67%`) | `+45/-4` vs `LCP1` |
| `LCP1` + `bge-small-zh-v15` (`m>=2.0`, default) | `838/900` (`93.11%`) | `+37/-1` vs `LCP1` |
| `LCP1` + `bge-small-zh-v15` (`m>=4.0`) | `822/900` (`91.33%`) | `+20/-0` vs `LCP1` |
| `LCP1` + `minirbt-h256` (`m>=2.0`, default) | `829/900` (`92.11%`) | `+30/-3` vs `LCP1` |
| `LCP1` + `minirbt-h256` (`m>=3.0`) | `821/900` (`91.22%`) | `+20/-1` vs `LCP1` |

### Mobile Latency & Memory (Real ARM64 Hardware)

Measured with [bench/ort_mobile_bench.cpp](bench/ort_mobile_bench.cpp) on **OnePlus 7 (GM1901, Snapdragon 855, `arm64-v8a`)**, ONNX Runtime `1.21.0`, `batch=5`, `seq=10`:

| Model | Cold Load | `p50` (1T) | `p50` (2T) | `p50` (4T) | 1T CPU | RSS Delta |
| --- | --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15` (`INT8-full`) | `163–167 ms` | `15.7 ms` | `9.8 ms` | `6.4 ms` | `15.5 ms` | `+47.5 MB` |
| `minirbt-h256` (`INT8`) | `192–237 ms` | `8.6 ms` | `6.5 ms` | `5.0 ms` | `8.5 ms` | `+36.0 MB` |

Additional trained candidates (`minirbt-h288`, `hfl/rbt3`, `uer/chinese_roberta_L-2_H-128`, `uer/chinese_roberta_L-4_H-256`, `uer/chinese_roberta_L-4_H-512`), offline `Qwen2.5` teacher evaluations, ONNX quantization comparisons, and all 36 raw GM1901 device benchmark rows are archived under [results/](results/). Note that `uer/*` repositories do **not** declare an explicit license on Hugging Face and are **not** recommended for redistribution.

## Limitations & On-Demand Usage Recommendations

- **Use this class of model strictly on demand, not as an always-on global reranker**: in real daily use with `rime-lince-android` (running `qwen-zh-hans.gram` + `translator/contextual_suggestions: true` with 2–4 character chunked commits), most local phrasing gains are already captured at decode time by the grammar model. Running a bidirectional cross-encoder unconditionally on every keystroke can hurt typing feel via candidate jitter, demotion of high-frequency function words, and late async swaps.
- Trigger inference only for **low-confidence ties, long-range topic disambiguation beyond the grammar n-gram window, or correction branches**; bypass short 1–2 char words, high-frequency words, and confident decoder outputs.
- Always enforce **same-length candidate comparison** (preferably by Unicode code-point length) so heterogeneous candidate pools and length bias never corrupt scoring.
- Use a conservative margin threshold (default `bestScore - top1Score >= 2.0` or higher), preserve original order on ties, enforce a strict latency timeout, and avoid mutating already-rendered candidates asynchronously.
- Vocabulary is pruned to single characters covering `rime/rime-lince` dictionaries + ASCII + common Chinese punctuation; rare out-of-vocab characters map to `[UNK]=1`.
- Benchmark accuracy reflects simplified Chinese speech/dialogue domains; domain-specific jargon or mixed-script slang may perform differently.

## v2 character-GRU boundary

[`lm/training/`](lm/training/) can train three-layer character GRU192, GRU256, or GRU320 models from a trainer's own authorized corpus and export dynamic INT8 ONNX. GRU256 is the balance comparison from this run, GRU192 is the lightweight comparison, and GRU320 is the reference. The model scores the complete candidate set produced by an IME; it is not a chat model, generator, Rime `.gram`, or APK. Keep the existing `qwen-zh-hans.gram` and use the scorer only for low-confidence reinforcement.

On OnePlus 7, standalone scorer merged p95 was `11.923/9.802/14.648 ms` (256/192/320), with RSS deltas `28.48/26.61/31.41 MiB`. The frozen old test is a repeated diagnostic, not a new blind test; old-test corrected/harmed counts were GRU256 `47/2`, GRU192 `36/1`, and GRU320 `39/1`. Full INT8 ranking agreement was `86.35%` for GRU256 and `88.65%` for GRU192, below the full-ranking gate, so speed alone does not support a production recommendation. Simulated key replay and independent cold-start full-group scorer results are separate; replay is not a real pinyin decoder chain. End-to-end input action latency, normal production input, and protected input were not accepted. See [`lm/reports/GRU_V2_REPORT_2027-01-01.md`](lm/reports/GRU_V2_REPORT_2027-01-01.md) and [`lm/TRAINING_GUIDE_en.md`](lm/TRAINING_GUIDE_en.md).

[v2.1.0-experimental](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.1.0-experimental)
supplies **three independent GRU256/192/320 INT8 ONNX experimental model bundles** plus reusable training tools.
256 is the tune-selected research balance, 192 is lighter, and 320 is a reference. The full-ranking quantization gate still fails, so these are not production recommendations.
The [model-bundle guide](lm/PRETRAINED_GUIDE_en.md) / [中文](lm/PRETRAINED_GUIDE.md) gives a working native Debug example, interfaces and private-runtime setup.

The real CE corpus contains 92,510 AISHELL-1, 46,728 KdConv and 21,382 CrossWOZ rows; competition groups were synthesized, while rejected D labels were not consumed.
OpenSLR, its metadata mirror and the original AISHELL authors explicitly state Apache-2.0. The transcript, reconstructed intake and frozen CE hashes are now bound.
`aishell_dev` is a historical name for this project's custom speaker pool, **not the official dev split**. The original tgz is unavailable; no official-archive verification is claimed.
The 5,483-token map is an ordered subset of the official MiniRBT vocabulary reused from v1, not a mixed-dictionary copy. Corpus, map and self-trained-weight rights are treated separately in the
[distribution audit](lm/DISTRIBUTION_AUDIT.md) and bundled NOTICE / weight-license files; a data license does not choose the weight license.
No corpora, chat records, Qwen, raw logs, runtime libraries or failed D artifacts are included. The earlier [v2.0.1 source prerelease](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.0.1-experimental) is preserved.

GRU256 round 3 p95 was 12.373 ms; GRU192 passed 12 ms in all three rounds. None reached an independent pooled p95 of 8 ms.
