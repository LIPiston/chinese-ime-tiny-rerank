# 第三方许可与归属声明

**中文** | [English](THIRD_PARTY_NOTICES_en.md)

本仓库整理了轻量级非 LLM 中文输入法神经重排器的文档、脚本、测速源码、评测结果与 Release 清单。不同组成部分适用各自的上游开源许可，详见下文。

## 1. 仓库脚本与工具

- `scripts/` 下的 Python 脚本迁移自 `rime-lince-android`，保留其原始 `# SPDX-License-Identifier: LGPL-2.1-or-later` 文件头。
- 文档、清单与仓库配置采用 **Apache-2.0** 许可（见 [LICENSE](LICENSE)）。

## 2. Release 模型包（通过 GitHub Releases 分发）

| 压缩包 | 基础模型 | 上游许可 | 说明 |
| --- | --- | --- | --- |
| `bge-small-zh-v15-v1.zip` | `BAAI/bge-small-zh-v1.5` | **MIT** | 词表裁剪（`21,128 -> 5,483`）+ 动态量化（`INT8-full`：MatMul、Gemm、Gather）。 |
| `minirbt-h256-v1.zip` | `hfl/minirbt-h256` | **Apache-2.0** | 词表裁剪（`21,128 -> 5,483`）+ 动态量化（`INT8`：MatMul、Gemm）。 |
| `minirbt-h288-v1.zip` | `hfl/minirbt-h288` | **Apache-2.0** | 词表裁剪（`21,128 -> 5,483`）+ 动态量化（`INT8-full`：MatMul、Gemm、Gather）。 |
| `hfl-rbt3-v1.zip` | `hfl/rbt3` | **Apache-2.0** | 词表裁剪（`21,128 -> 5,483`）+ 动态量化（`INT8-full`：MatMul、Gemm、Gather）。 |

每个 Release `.zip` 压缩包内均单独附带对应的 `NOTICE.md`。

## 3. 离线蒸馏教师（不随包分发）

| 模型 | 许可 | 用途 |
| --- | --- | --- |
| `Qwen/Qwen2.5-1.5B` | **Apache-2.0** | 仅在桌面 GPU 离线运行，用于生成蒸馏软标签排序。本仓库及 Release 模型包均**不包含**任何教师模型权重或二进制文件。 |

## 4. 训练数据集（不随包分发）

所有训练均严格仅使用训练集/开发集，零测试集/验证集/验收集泄漏：

| 数据集 | 使用的切分 | 许可 |
| --- | --- | --- |
| **AISHELL-1**（OpenSLR SLR33） | `dev` 子集（`sha256(speaker)%100 >= 20`，排除验收说话人） | **Apache-2.0** |
| **KdConv**（`film` / `music` / `travel`） | `train.json` | **Apache-2.0** |
| **CrossWOZ** | `train.json` | **Apache-2.0** |

## 5. 词表裁剪参考词典

- 使用 `rime/rime-lince` `cn_dicts/{base,ext}.dict.yaml` 确定词表裁剪时保留的单字 token（`21,128 -> 5,483`）。
- 原始词典**未**打包进本仓库。

## 6. 运行时与工具链依赖

- [ONNX Runtime](https://github.com/microsoft/onnxruntime)（MIT）— 用于 CPU / ARM64 端侧推理与真机测速（`bench/ort_mobile_bench.cpp`）。
- [PyTorch](https://github.com/pytorch/pytorch)（BSD-style）与 [Hugging Face Transformers](https://github.com/huggingface/transformers)（Apache-2.0）— 用于离线训练与导出。

## 7. v2 字符 GRU 工具和权重分发边界

- `lm/training/` 中新增的训练、评测、校准、导出、验证源码、微型样例和文档属于本仓 Apache-2.0 范围。
- 工具只依赖用户自行安装的 Python、NumPy、PyTorch、ONNX 和 ONNX Runtime；依赖本身不随仓库复制，许可证分别见其上游项目。
- 本轮实验使用的 AISHELL-1、KdConv、CrossWOZ 语料和 `rime-lince` `base/ext` 混合词表不随仓库或 Release 分发。词表 Credits 列有 GPL/LGPL、MIT、CC BY、CC BY-SA、研究用途限制以及来源尚未完全恢复的项目，不能把混合词表或其派生 GRU 权重默认视为 Apache-2.0/MIT。
- 因上述权利尚未逐项获得足够明确的公开再分发依据，`v2.0.0-experimental` 不包含 GRU192/256/320 权重、训练数据、Qwen 教师权重、缓存、原始日志或失败 D 产物。训练者必须自行审核自己的数据、词表和派生权重。
