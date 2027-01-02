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

## 4. 训练数据集（本次不分发）

历史模型与 v2 使用的原句来自公开第三方语料；合成候选组不等于原句自产。本轮 GRU 的冻结 CE 行数为 AISHELL-1 **92,510**、KdConv **46,728**（film 24,219 + music 12,703 + travel 9,806）、CrossWOZ **21,382**，合计 **160,620**。这是行数，不是对话数。仅使用获准 train/dev 池，并按来源组划分去重；旧 test 的反复诊断不构成新盲测。

| 官方来源 | 使用池 | 官方许可证据及范围 |
| --- | --- | --- |
| [AISHELL-1 / OpenSLR33](https://www.openslr.org/33/) | 本项目自定义说话人池；本地历史名 dev，非官方 dev | OpenSLR、[镜像元数据](https://openslr.elda.org/resources/33/info.txt)及[原发布团队](https://arxiv.org/html/1709.05522v1#S1)明示 Apache-2.0 覆盖语音和转写；92,510 训练对全数绑定 v0.8 原文，哈希见审计。未发现academic-only或禁止权重公开条款。 |
| [KdConv](https://github.com/thu-coai/KdConv) | film/music/travel train | 官方仓库根 [Apache-2.0](https://github.com/thu-coai/KdConv/blob/master/LICENSE)，README 将 data 目录列为数据集。 |
| [CrossWOZ](https://github.com/thu-coai/CrossWOZ) | train | 官方仓库根 [Apache-2.0](https://github.com/thu-coai/CrossWOZ/blob/master/LICENSE)，README 将 data/crosswoz 列为数据。 |

原数据再分发、训练使用和衍生权重公开是不同问题；不从某个原数据限制直接推出权重禁止分发。详细证据、哈希和追溯局限见 [分发审计](lm/DISTRIBUTION_AUDIT.md)。

## 5. 字符词表筛选

历史导出器使用 base/ext 词典中的字符集合筛选上游 token，并保留特殊 token、ASCII 和标点；原始词典不打包。v2 实际直接复用 v1 `minirbt-h256-v1.zip` 内的5483项字符映射，SHA256 `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb`。它是官方 MiniRBT 词表的严格有序子集，包含单字符及5个特殊 token，不是混合词典全文。词典仅用于字符筛选不意味着所有词典条款必然传递给模型；详见审计的固定上游 revision 与筛选边界。公开新工具从自带 train 文本建词表，不分发历史映射。

## 6. 运行时与工具链依赖

- [ONNX Runtime](https://github.com/microsoft/onnxruntime)（MIT）— 用于 CPU / ARM64 端侧推理与真机测速（`bench/ort_mobile_bench.cpp`）。
- [PyTorch](https://github.com/pytorch/pytorch)（BSD-style）与 [Hugging Face Transformers](https://github.com/huggingface/transformers)（Apache-2.0）— 用于离线训练与导出。

## 7. v2 工具与权重状态

`lm/training/` 的 SPDX 文件头区分新增 Apache-2.0 工具/样例与 LGPL-2.1-or-later 适配训练/图优化/原生工具；不能统称全部 Apache。完整对应表见 [lm/NOTICE](lm/NOTICE.md)，许可文本在 LICENSE 和 LICENSES/。依赖由用户自行安装，不复制进源码资产。

v2.0.1-experimental 是保留不变的历史源码预发布；v2.1.0-experimental 独立提供真实 GRU192/256/320 INT8 成品及源码工具。三款从随机初始化做 CE 训练，不含 MiniRBT/Qwen 预训练权重，未消费失败 D 标签。AISHELL 发布方及转写/intake证据已解除来源与许可待核项，未留存原tgz仅是追溯局限，不是禁发依据。权利人明确为本次三款自有权重选择 Apache-2.0，各模型包单列完整文本，不能从语料许可推定。历史字符映射只随模型包分发并保留官方MiniRBT词表Apache-2.0归属；原生工具LGPL、新增适配器Apache各自保留。不上传语料、Qwen、缓存或原始日志，旧资产不覆盖。

## 8. v2.2.0 `arm_general_u1_kl` 成品（`u1-lm.bin` 与 ONNX 包）

v2.2.0 Release 提供 `u1-lm.bin`（`RLU1`，纯 C++ 推理，零 ONNX Runtime）、`u1-lm.bin.manifest.json`、`arm_general_u1_kl-gru256-int8-onnx-v2.2.0.zip` 与 `SHA256SUMS`。权重文件（`u1-lm.bin`、`step-int8.onnx`、`graphs/*.onnx`）由权利人明确选择 **Apache-2.0**，延续 2027-01-02 对 v2.1.0 三款自训练 GRU 权重的声明；该授权仅覆盖权重文件，不扩展到语料、字符映射、工具或依赖。ONNX 包内的 `LICENSE`、`NOTICE.md` 与内层 `SHA256SUMS` 单列完整文本与归属。模型从本项目 v2.1.0 自训练 GRU256 检查点热启动；不含任何 MiniRBT/Qwen 预训练参数，未消费失败 D 标签。

本轮训练使用的来源（均不随包分发）：

| 来源 | 使用池 | 许可 | 说明 |
| --- | --- | --- | --- |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) config `20231101.zh` | train 10,000 + CE 9,760 + tune 600 + blind 500 句 | **CC-BY-SA-3.0 / GFDL**（Wikimedia） | dataset sha `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`；仅用于本项目训练、调参与盲测，原文不随包分发。 |
| [silver/lccc](https://huggingface.co/datasets/silver/lccc)（`lccc_base_valid.jsonl.gz`） | train 2,400 + CE 7,840 + tune 600 + blind 500 句 | **MIT** | 数据集卡标注 MIT；revision `5bd582fa28cd7143f2f9c852e08e23089d677c44`，文件 sha256 `5cc27e7ac3447c5a31386178f82ff01cab56e27827445ef8d429809301491759`。 |
| [AISHELL-1 / OpenSLR33](https://www.openslr.org/33/) | 自定义说话人池：train 3,600 + CE 15,000 | **Apache-2.0** | 发布方、镜像元数据与原作者明示覆盖语音与转写；311 个允许说话人；`aishell_dev` 是自定义池历史名，**非官方 dev 划分**。 |
| [CrossWOZ](https://github.com/thu-coai/CrossWOZ) | train 切片 | **Apache-2.0** | 官方仓库根 LICENSE；经 `frozen-v1/train_ce` 切片，已排除所有既有 eval/tune/blind 哈希。 |
| [KdConv](https://github.com/thu-coai/KdConv) | train 切片 | **Apache-2.0**（上游仓库根 LICENSE，2027-01-02 复核） | v4 内部构建报告表格误记为 MIT；公开声明以上游 Apache-2.0 为准，与本仓库 `lm/DISTRIBUTION_AUDIT.md` 一致。 |
| `Qwen/Qwen2.5-1.5B`（离线教师） | 仅训练数据的 KL 目标 | **Apache-2.0** | revision `8faed761d45a263340a0528343f099c05c9a4323`；379,166 条唯一训练 `Sentence` 串；tune/blind 未评分；**不随包分发**。 |

字符映射沿用 v1 包的 5,483 项 `vocab-pruned.txt`（官方 MiniRBT 词表有序子集，SHA-256 `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb`，Apache-2.0 归属）；运行时依赖（如 ONNX Runtime，MIT）不随包分发。公开成品不含语料、聊天记录/对话、Qwen 权重、原始日志或运行库；`export.json` 仅含导出元数据与文件哈希（其中 `step-fp32.onnx` 不随包分发）。语料再分发、训练使用与自训练权重许可是不同问题；`v1.0.0` 与 `v2.1.0-experimental` 的标签、附件与说明保持不变。
