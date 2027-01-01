# 模型卡：`lince-ime-models`

**中文** | [English](MODEL_CARD_en.md)

轻量级、**非 LLM** 的中文输入法端侧神经交叉编码器（Cross-Encoder）重排器。在零泄漏公开语料上通过列表级知识蒸馏微调，并经单字词表裁剪与动态 INT8 量化导出为 ONNX。

> 上半部分描述 [v1.0.0 Release](https://github.com/LIPiston/lince-ime-models/releases/tag/v1.0.0) 中保持不变的稳定交叉编码器包。v2 字符 GRU 为独立实验成品与可复用工具，见下方。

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

1. **AISHELL-1 自定义说话人池**（本地历史名 `dev`，非官方 dev；OpenSLR SLR33，Apache-2.0）：排除验收说话人（`sha256(speaker)%100 < 20`）。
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

## v2 字符 GRU 实验边界

[`lm/training/`](lm/training/) 可以用训练者自己获准的语料训练三层字符 GRU192、GRU256 或 GRU320，并导出动态 INT8 ONNX。GRU256 是本轮的平衡对照，GRU192 是轻量对照，GRU320 是参考基线。模型用途是对 IME 已生成的完整候选集计算字符序列分数；它不是聊天模型、生成式输入法、可直接导入 Rime 的 `.gram` 或 APK。建议保留现有 `qwen-zh-hans.gram`，只在低置信度时补充重排。

OnePlus 7 独立 scorer 合并 p95（256/192/320）为 `11.923/9.802/14.648 ms`，RSS 增量为 `28.48/26.61/31.41 MiB`。冻结后的旧 test 只是重复诊断，不是新盲测；旧 test 改对/改错分别为 GRU256 `47/2`、GRU192 `36/1`、GRU320 `39/1`。INT8 完整排序一致率为 GRU256 `86.35%`、GRU192 `88.65%`，未达到完整排序门，因此速度结果不能单独支持生产推荐。模拟逐键缓存回放与独立冷启动整组 scorer 分开报告，回放不是真实拼音解码链；端到端输入法 action、正常生产输入和保护输入未验收。详见 [`lm/reports/GRU_V2_REPORT_2027-01-01.md`](lm/reports/GRU_V2_REPORT_2027-01-01.md) 和 [`lm/TRAINING_GUIDE.md`](lm/TRAINING_GUIDE.md)。

本次 [v2.1.0-experimental](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.1.0-experimental)
提供 **GRU256、GRU192、GRU320 三款独立 INT8 ONNX 实验成品包**，以及可复用训练工具。
256 是 tune 选定的研究折中，192 较轻，320 供参考；完整排序量化门仍未通过，不作为生产推荐。
[成品包用法](lm/PRETRAINED_GUIDE.md) / [English](lm/PRETRAINED_GUIDE_en.md) 给出原生 Debug 最小评分示例、接口和运行库准备步骤。

正式 CE 原句来自 AISHELL-1 92,510 条、KdConv 46,728 条、CrossWOZ 21,382 条；自产的是候选竞争组，D 教师标签未消费。
AISHELL 发布页、镜像元数据与原发布团队均明示 Apache-2.0；历史转写、重建 intake 与冻结 CE 的哈希链已核对。
`aishell_dev` 是本项目自定义说话人池的历史名字，**不是官方 dev 划分**；未保留原始 tgz 是追溯局限，不是已核验官方归档的声明。
5483 项字符映射是 v1 包及官方 MiniRBT 词表的有序子集，不是整个混合词典。语料、字符映射与自训练权重的授权分别说明于
[分发审计](lm/DISTRIBUTION_AUDIT.md) 和包内 NOTICE / 权重许可文件，不能从数据许可替权重选择许可。
公开成品不含语料、聊天记录、Qwen、原始日志、运行库或失败 D；旧 [v2.0.1 源码预发布](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.0.1-experimental) 保持原样。

256 第三轮 p95 为 12.373 ms，192 三轮均低于 12 ms，三款独立合并 p95 均未达到 8 ms。
