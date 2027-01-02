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

## 8. v2.2.0 `arm_general_u1_kl` release (`u1-lm.bin` and ONNX bundle)

The v2.2.0 Release supplies `u1-lm.bin` (`RLU1`, pure C++ inference, zero ONNX Runtime), `u1-lm.bin.manifest.json`, `arm_general_u1_kl-gru256-int8-onnx-v2.2.0.zip` and `SHA256SUMS`. The weight files (`u1-lm.bin`, `step-int8.onnx`, `graphs/*.onnx`) are licensed under **Apache-2.0** as explicitly selected by the owner, consistent with the 2027-01-02 grant for the three v2.1.0 self-trained GRU weights; that grant covers the weight files only and does not extend to corpora, the character map, tooling or dependencies. The bundle's `LICENSE`, `NOTICE.md` and inner `SHA256SUMS` state the complete text and attribution separately. The model was warm-started from this project's own v2.1.0 self-trained GRU256 checkpoint; it contains no MiniRBT/Qwen pretrained parameters and consumed no rejected D labels.

Sources used for this round (none redistributed):

| Source | Pool used | License | Notes |
| --- | --- | --- | --- |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) config `20231101.zh` | train 10,000 + CE 9,760 + tune 600 + blind 500 sentences | **CC-BY-SA-3.0 / GFDL** (Wikimedia) | dataset sha `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`; used only for training, tuning and blind evaluation in this project; no source text is redistributed. |
| [silver/lccc](https://huggingface.co/datasets/silver/lccc) (`lccc_base_valid.jsonl.gz`) | train 2,400 + CE 7,840 + tune 600 + blind 500 sentences | **MIT** | dataset card declares MIT; revision `5bd582fa28cd7143f2f9c852e08e23089d677c44`, file sha256 `5cc27e7ac3447c5a31386178f82ff01cab56e27827445ef8d429809301491759`. |
| [AISHELL-1 / OpenSLR33](https://www.openslr.org/33/) | custom speaker pool: train 3,600 + CE 15,000 | **Apache-2.0** | publisher, metadata mirror and original authors state coverage for speech and transcripts; 311 allowed speakers; `aishell_dev` is the custom pool's historical name, **not the official dev split**. |
| [CrossWOZ](https://github.com/thu-coai/CrossWOZ) | train slice | **Apache-2.0** | official repository root LICENSE; slice taken via `frozen-v1/train_ce`, excluding all prior eval/tune/blind hashes. |
| [KdConv](https://github.com/thu-coai/KdConv) | train slice | **Apache-2.0** (upstream repository root LICENSE, rechecked 2027-01-02) | the internal v4 build report mislabeled it MIT; the public statement follows the upstream Apache-2.0 LICENSE, consistent with `lm/DISTRIBUTION_AUDIT.md`. |
| `Qwen/Qwen2.5-1.5B` (offline teacher) | KL targets on training data only | **Apache-2.0** | revision `8faed761d45a263340a0528343f099c05c9a4323`; 379,166 unique training `Sentence` strings; tune/blind never scored; **not redistributed**. |

The character map is the 5,483-entry `vocab-pruned.txt` reused from the v1 bundle (ordered subset of the official MiniRBT vocabulary, SHA-256 `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb`, Apache-2.0 attribution). Runtime dependencies (e.g. ONNX Runtime, MIT) are not bundled. No corpora, chat logs/conversations, Qwen weights, raw logs or runtime libraries are shipped; `export.json` carries only export metadata and file hashes (`step-fp32.onnx` is not shipped). Raw-data redistribution, training use and self-trained weight licensing are separate questions; the `v1.0.0` and `v2.1.0-experimental` tags, assets and notes remain unchanged.
