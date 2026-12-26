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

## 4. Training Datasets (Not Distributed)

All training used strictly train/dev splits with zero acceptance/test/val leakage:

| Dataset | Split Used | License |
| --- | --- | --- |
| **AISHELL-1** (OpenSLR SLR33) | `dev` subset (`sha256(speaker)%100 >= 20`, excluding acceptance speakers) | **Apache-2.0** |
| **KdConv** (`film`, `music`, `travel`) | `train.json` | **Apache-2.0** |
| **CrossWOZ** | `train.json` | **Apache-2.0** |

## 5. Dictionary Used for Vocabulary Pruning

- `rime/rime-lince` `cn_dicts/{base,ext}.dict.yaml` was used to determine single-character tokens retained during vocabulary pruning (`21,128 -> 5,483`).
- Raw dictionaries are **not** bundled inside this repository.

## 6. Runtime / Tooling Dependencies

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT) — used for CPU / ARM64 mobile inference and benchmarking (`bench/ort_mobile_bench.cpp`).
- [PyTorch](https://github.com/pytorch/pytorch) (BSD-style) & [Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache-2.0) — used offline for training and export.
