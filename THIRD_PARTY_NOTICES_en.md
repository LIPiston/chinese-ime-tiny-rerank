# Third-Party Notices

[中文](THIRD_PARTY_NOTICES.md) | **English**

This repository packages documentation, tooling, benchmarks, and release manifests for lightweight, non-LLM Chinese IME neural reranker models. Different components carry distinct upstream licenses as listed below.

## 1. Repository Scripts & Tooling

- Python scripts under `scripts/` were migrated from `rime-lince-android` and retain their original `# SPDX-License-Identifier: LGPL-2.1-or-later` file headers.
- Documentation, manifests, and repository metadata are provided under **Apache-2.0** (see [LICENSE](LICENSE)).

## 2. Release Model Bundles (distributed via GitHub Releases)

| Bundle | Base Model | Upstream License | Notes |
| --- | --- | --- | --- |
| `bge-small-zh-v15-v1.zip` | `BAAI/bge-small-zh-v1.5` | **MIT** | Vocab-pruned (`21,128 -> 5,483`) and dynamically quantized (`INT8-full`: MatMul, Gemm, Gather). |
| `minirbt-h256-v1.zip` | `hfl/minirbt-h256` | **Apache-2.0** | Vocab-pruned (`21,128 -> 5,483`) and dynamically quantized (`INT8`: MatMul, Gemm). |
| `minirbt-h288-v1.zip` | `hfl/minirbt-h288` | **Apache-2.0** | Vocab-pruned (`21,128 -> 5,483`) and dynamically quantized (`INT8-full`: MatMul, Gemm, Gather). |
| `hfl-rbt3-v1.zip` | `hfl/rbt3` | **Apache-2.0** | Vocab-pruned (`21,128 -> 5,483`) and dynamically quantized (`INT8-full`: MatMul, Gemm, Gather). |

Each release `.zip` archive also includes its own `NOTICE.md`.

## 3. Offline Distillation Teacher (Not Distributed)

| Model | License | Role |
| --- | --- | --- |
| `Qwen/Qwen2.5-1.5B` | **Apache-2.0** | Used strictly offline on desktop GPU to generate soft-label rankings for distillation. No teacher weights or binaries are included in this repository or its release bundles. |

## 4. Training datasets (not included in this asset)

Source sentences come from public third-party corpora; synthesized competition groups do not make the source text original. The frozen GRU CE file has **92,510 AISHELL-1**, **46,728 KdConv** (film 24,219 + music 12,703 + travel 9,806), and **21,382 CrossWOZ** rows: **160,620** total, not dialogue counts. Only authorized train/dev pools were used with group-disjoint splits/deduplication; repeated old-test diagnostics are not a new blind test.

| Official source | Pool | Stated license and coverage |
| --- | --- | --- |
| [AISHELL-1 / OpenSLR33](https://www.openslr.org/33/) | Custom speaker pool; historical local name dev, not official dev | OpenSLR, its [metadata mirror](https://openslr.elda.org/resources/33/info.txt) and the [original authors](https://arxiv.org/html/1709.05522v1#S1) explicitly declare Apache-2.0 for speech/transcripts. All 92,510 training pairs are bound to v0.8 text; see audit hashes. No academic-only or weight-publication prohibition was found. |
| [KdConv](https://github.com/thu-coai/KdConv) | film/music/travel train | Root [Apache-2.0](https://github.com/thu-coai/KdConv/blob/master/LICENSE); README identifies data as the dataset. |
| [CrossWOZ](https://github.com/thu-coai/CrossWOZ) | train | Root [Apache-2.0](https://github.com/thu-coai/CrossWOZ/blob/master/LICENSE); README identifies data/crosswoz as the data. |

Raw-data redistribution, training use and publication of derived weights are separate questions. An original-data restriction does not by itself establish a prohibition on trained weights. See the [distribution audit](lm/DISTRIBUTION_AUDIT.md) for evidence, hashes and outstanding checks.

## 5. Character-vocabulary selection

The historical exporter filters upstream tokens using characters in base/ext dictionaries, retaining specials, ASCII and punctuation; raw dictionaries are not packaged. v2 directly reuses the v1 minirbt-h256 bundle map: 5,483 entries, SHA256 `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb`. It is a strictly ordered subset of the official MiniRBT vocabulary: single characters plus five specials, not the mixed dictionary itself. Character-assisted filtering does not automatically carry every dictionary term into weights. The audit records a fixed upstream revision and verification limits. Public tools build a fresh train-only vocabulary from the trainer's own text; the historical map is excluded.

## 6. Runtime / Tooling Dependencies

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT) — used for CPU / ARM64 mobile inference and benchmarking (`bench/ort_mobile_bench.cpp`).
- [PyTorch](https://github.com/pytorch/pytorch) (BSD-style) & [Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache-2.0) — used offline for training and export.

## 7. v2 tools and weight status

SPDX headers under `lm/training/` distinguish Apache-2.0 additions/examples from LGPL-2.1-or-later adapted training, optimization and native tools. Do not label everything Apache. See [lm/NOTICE](lm/NOTICE.md); full texts are in LICENSE and LICENSES/. Dependencies are installed by the user, not bundled with source.

v2.0.1-experimental remains the historical source-only release. v2.1.0-experimental separately supplies actual GRU192/256/320 INT8 bundles and source tools. The GRUs were CE-trained from random initialization, include no MiniRBT/Qwen pretrained weights and consume no rejected D labels. The input-source/license hold is resolved by the AISHELL publisher and transcript/intake evidence in the audit; a missing historical tgz is a provenance limitation, not a redistribution prohibition. The owner expressly chose Apache-2.0 for these three self-trained weights on 2027-01-02; each model package includes its complete text separately. The historical character map is included only with model assets, attributed to the official MiniRBT vocabulary (Apache-2.0); native tools retain LGPL and new adapters Apache. No corpora, Qwen, caches or raw logs are uploaded, and old release assets are preserved.
