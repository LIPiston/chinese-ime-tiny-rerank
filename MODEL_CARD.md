# 模型卡：`chinese-ime-tiny-rerank`

**中文** | [English](MODEL_CARD_en.md)

轻量级、**非 LLM** 的中文输入法端侧神经交叉编码器（Cross-Encoder）重排器。在零泄漏公开语料上通过列表级知识蒸馏微调，并经单字词表裁剪与动态 INT8 量化导出为 ONNX。

## 模型变体

| 模型 ID | 基础模型 | 许可 | 量化方式 | 词表裁剪 | 压缩包体积 | `model.onnx` 体积 |
| --- | --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15` ★ | `BAAI/bge-small-zh-v1.5` | **MIT** | `INT8-full`（MatMul + Gemm + Gather） | `21,128 -> 5,483` | `13,557,120` B (12.93 MB) | `16,025,051` B |
| `minirbt-h256` ★ | `hfl/minirbt-h256` | **Apache-2.0** | `INT8`（MatMul + Gemm） | `21,128 -> 5,483` | `10,140,456` B (9.67 MB) | `11,251,564` B |
| `minirbt-h288` | `hfl/minirbt-h288` | **Apache-2.0** | `INT8-full`（MatMul + Gemm + Gather） | `21,128 -> 5,483` | `6,816,663` B (6.50 MB) | `8,111,503` B |
| `hfl-rbt3` | `hfl/rbt3` | **Apache-2.0** | `INT8-full`（MatMul + Gemm + Gather） | `21,128 -> 5,483` | `22,360,832` B (21.32 MB) | `26,201,294` B |

完整 SHA-256 校验值见 [models/manifest.json](models/manifest.json)。

## 适用场景

- 端侧中文输入法（如 `librime` / Android）的**同字长同音候选词重排**。
- 可作为按需下载的可选增强包，推荐叠加在轻量静态 `LCP1` 精确词对表之后使用。
- 严格**非生成式模型 / 非 LLM**，所有推理均在本地离线完成，不上传任何用户输入文本。

## 训练数据与零泄漏协议

严格仅使用训练集/开发集，确保零测试集/验证集/验收集泄漏：

1. **AISHELL-1 `dev`**（OpenSLR SLR33，Apache-2.0）：排除验收说话人（`sha256(speaker)%100 < 20`）。
2. **KdConv `train`**（`film` / `music` / `travel` `train.json`，Apache-2.0）。
3. **CrossWOZ `train`**（`train.json`，Apache-2.0）。
4. **内部 `train-tune` 验证切分**：从训练池内部确定性切分 5%（`sha256("neural-tune:" + source_group)%100 < 5`），用于早停与检查点选择。
5. **蒸馏规模**：`184,527` 组实证同音竞争组 + `150,000` 组由离线桌面 GPU 运行 `Qwen/Qwen2.5-1.5B`（Apache-2.0，仅作离线教师，不随包分发）生成的软标签。
6. **词表裁剪**：保留特殊 token、可打印 ASCII、常用中文标点及 `rime/rime-lince` `cn_dicts/{base,ext}.dict.yaml` 中出现的单字（`21,128 -> 5,483`）。

## 评测结果

### 准确率 — 900 例真实 `librime` Top-5 基准

由 `AISHELL-1`（300）+ `KdConv+CrossWOZ test`（300）+ `KdConv-dev+CrossWOZ-val`（300）组成，理论 Top-5 上限为 `894/900`。

| 配置 | Top-1 准确率 | 相对上一层变化 |
| --- | --- | --- |
| 基线 Rime | `704/900` (`78.22%`) | — |
| 静态 `LCP1` | `802/900` (`89.11%`) | `+98/-0`（vs 基线） |
| `LCP1` + `bge-small-zh-v15`（`m>=1.0`） | `843/900` (`93.67%`) | `+45/-4`（vs `LCP1`） |
| `LCP1` + `bge-small-zh-v15`（`m>=2.0`，默认） | `838/900` (`93.11%`) | `+37/-1`（vs `LCP1`） |
| `LCP1` + `bge-small-zh-v15`（`m>=4.0`） | `822/900` (`91.33%`) | `+20/-0`（vs `LCP1`） |
| `LCP1` + `minirbt-h256`（`m>=2.0`，默认） | `829/900` (`92.11%`) | `+30/-3`（vs `LCP1`） |
| `LCP1` + `minirbt-h256`（`m>=3.0`） | `821/900` (`91.22%`) | `+20/-1`（vs `LCP1`） |

### 端侧延迟与内存（ARM64 真机实测）

使用 [bench/ort_mobile_bench.cpp](bench/ort_mobile_bench.cpp) 在 **OnePlus 7（GM1901，骁龙 855，`arm64-v8a`）**、ONNX Runtime `1.21.0`、`batch=5`、`seq=10` 下测得：

| 模型 | 冷加载 | `p50`（1T） | `p50`（2T） | `p50`（4T） | 1T CPU | RSS 增量 |
| --- | --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15`（`INT8-full`） | `163–167 ms` | `15.7 ms` | `9.8 ms` | `6.4 ms` | `15.5 ms` | `+47.5 MB` |
| `minirbt-h256`（`INT8`） | `192–237 ms` | `8.6 ms` | `6.5 ms` | `5.0 ms` | `8.5 ms` | `+36.0 MB` |

其余已训练候选模型（`minirbt-h288`、`hfl/rbt3`、`uer/chinese_roberta_L-2_H-128`、`uer/chinese_roberta_L-4_H-256`、`uer/chinese_roberta_L-4_H-512`）、离线 `Qwen2.5` 教师评测、ONNX 量化对比及全部 36 组 GM1901 原始测速记录均归档在 [results/](results/)。请注意：`uer/*` 仓库未在 Hugging Face 显式声明 license，**不建议**对外分发其衍生权重。

## 局限性与按需使用建议

- **此类模型必须按需使用，不建议默认全局常驻重排**：在 `rime-lince-android` 的真实日用复盘中，当底座已启用 `qwen-zh-hans.gram` + `translator/contextual_suggestions: true` 并采用 2～4 字分节上屏打法时，离线 Top-1 收益大部分已被解码期语法模型消化；若无条件对每次击键介入重排，反而会因候选抖动、误杀高频虚词/骨架词以及异步翻位带来负体感。
- 建议仅在**低置信度平局、跨句长程主题消歧或纠错分支**按需触发；1～2 字短词、高频词与高置信度解码结果应直接 bypass。
- 接入时务必保持**同字长候选词比较**（建议按 Unicode 码点长度对齐），避免异构候选池中的长度偏置干扰打分。
- 建议使用保守阈值（默认 `bestScore - top1Score >= 2.0` 或更高），平局时保持输入法原顺序；并配合硬超时熔断，避免在候选渲染后异步抢位。
- 词表已裁剪为覆盖 `rime/rime-lince` 词典、ASCII 与常用中文标点的单字，生僻字/未登录字映射到 `[UNK]=1`。
- 评测基准主要覆盖简体中文语音转写与多轮对话领域；特定行业术语、网络俚语或中英混输场景下的表现可能有所不同。
