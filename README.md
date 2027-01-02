# lince-ime-models

**中文** | [English](README_en.md)

本仓库由 `chinese-ime-tiny-rerank` 更名而来，GitHub 地址是
[LIPiston/lince-ime-models](https://github.com/LIPiston/lince-ime-models)。旧版
`v1.0.0` 稳定模型包保持原样；最新成品是 `v2.2.0` 的 `arm_general_u1_kl`（见下节），
字符 GRU 训练工具、早期实验成品和摘要见下方“v2 工具与实验成品”部分。

## v2.2.0 发布：U1 纯 C++ 字符 GRU（`arm_general_u1_kl`）

[v2.2.0](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.2.0)（当前 Latest）
发布 `P1D-v4` 冻结选定的 `arm_general_u1_kl` GRU256 INT8 成品；完整实测与限制见
[`lm/reports/U1_V4_REPORT_2027-01-02.md`](lm/reports/U1_V4_REPORT_2027-01-02.md)。

| 附件 | 内容 | 体积 | SHA-256 |
| --- | --- | ---: | --- |
| `u1-lm.bin` | `RLU1` 格式，纯 C++ 推理，**不需要 ONNX Runtime**；放入 `rime-lince-android` 应用私有 `files/scored-lm/u1-lm.bin`（不随 APK 打包） | `4,151,924` B | `4ca5ee2d8e2b9c6e5f09e3dce394b7dc05561edfa588a515795c557df6c71b9d` |
| `u1-lm.bin.manifest.json` | `RLU1` 头与四图来源哈希 | `1,446` B | `82a4229c427d9c242cbaa88f514c0ab23b658951388cced878be0be9ba173b10` |
| `arm_general_u1_kl-gru256-int8-onnx-v2.2.0.zip` | `step-int8.onnx`、`graphs/` 四图、`vocab-pruned.txt`、`export.json`、`LICENSE`、`NOTICE.md`、内层 `SHA256SUMS` | `7,242,461` B | `e22dde015ab912aec8dea0cfd2bfc4184ffb31b8bc977f39354895d98834265f` |
| `SHA256SUMS` | 以上 3 个附件的校验和 | `278` B | — |

模型为 3 层字符 GRU256（hidden 256，5,483 项字符映射，BOS=2），从本项目 v2.1.0 自训练
GRU256 热启动；18,000 句 / 54,000 行训练集上做 Stage A 字符 CE + 教师 KL + U1 列表级 CE
（`β=1.00, λ_edit=2.0`），冻结后仅用 `v4_tune` 选择 `zero_broken`（`β=0.1, λ=0.5`）。

新盲测 `v4_blind_eval`（1,000 句 × 3 = 3,000 行，500 通用 + 500 对话，与既有语料零重叠，
冻结后单次评估）：

| 配置 | top1 | top3 | top8 | typo_top1 | clean 修正/破坏/净 |
| --- | ---: | ---: | ---: | ---: | --- |
| `.gram` 基线 | `1505` (50.2%) | `1778` | `1882` | `883` | 0/0/+0 |
| **`arm_general_u1_kl` INT8 `zero_broken`（β=0.1, λ=0.5）** | **`1521` (50.7%)** | **`1841`** | **`1995`** | **`893`** | **6/0/+6** |
| `arm_general_u1_kl` INT8 `clean_safe_max`（β=0.25, λ=0.5） | `1537` (51.2%) | `1852` | `1988` | `915` | 5/5/0 |

- 相对 `.gram`：top1 `+16`、top3 `+63`、top8 `+113`；通用 `+5`（812→817）、对话 `+11`（693→704）；clean 行修正 6、破坏 0。
- 域外旧基准（`zero_broken`，仅诊断，非新盲测）：`heldout-v7` 213→214、`short` 23→22、`multi` 21→22、post-unblinded `lattice` 125→124（top8 +6）。
- OnePlus 7 纯 C++（`scored-lm.cpp`，Debug，零 ORT）：冷加载 13.7 ms、RSS `+4,376 KB`（约 `+4.3 MiB`）、56 次查询 p50 5.25 ms / p95 14.11 ms / max 20.28 ms（1 次 20 ms 预算整批回退，`invalid=0`，无崩溃/ANR）。
- **限制**：raw `Sentence` 准确率 `34.1%` 仍低于 `.gram` `44.6%` 与 `Qwen2.5-1.5B` `59.4%`，盲测收益来自 U1 列表级训练与候选路由；C++ 与 ORT 存在量化边界差异（mean `0.00057` nats、max `0.0349`，3,000/3,000 盲测候选菜单一致）；`T1/T2/T4` 探针未翻转；`u1-lm.bin` 是可选侧载实验模型，不打包进 `rime-lince-android` APK。
- **许可与来源**：自训练权重 Apache-2.0；语料 `wikimedia/wikipedia` `20231101.zh`（CC-BY-SA-3.0 / GFDL）、`silver/lccc`（MIT）、AISHELL-1 自定义说话人池（Apache-2.0，非官方 dev）、CrossWOZ（Apache-2.0）、KdConv（Apache-2.0，上游仓库根 LICENSE）；离线教师 `Qwen/Qwen2.5-1.5B`（Apache-2.0，不随包分发）；字符映射为 5,483 项官方 MiniRBT 词表有序子集；成品不含语料、聊天记录、Qwen 权重或运行库。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## v2 工具与实验成品

[`lm/training/`](lm/training/) 提供路径可配置的语料转换、按 `group_id` 切分
train/tune/test、词表生成/加载、GRU192/256/320 训练、top1/3/8 评测、tune-only
校准、动态 INT8 ONNX 导出和分数/完整排序验证。入口和可替换语料格式见
[`lm/TRAINING_GUIDE.md`](lm/TRAINING_GUIDE.md) / [English guide](lm/TRAINING_GUIDE_en.md)。

GRU 是对输入法已有候选全集计算 `log P(candidate | context)` 的字符级 scorer，
不是聊天模型、生成式输入法、可直接导入 Rime 的 `.gram`、APK 或拼音候选生成器。
tune 选定 GRU256 作为研究平衡对照，GRU192 为轻量对照，GRU320 为参考；必须保留现有
`qwen-zh-hans.gram`，仅在低置信度窄缝按需补强。OnePlus 7 上完整
候选组独立 scorer 合并 p95 为 11.923/9.802/14.648 ms（256/192/320），RSS
增量为 28.48/26.61/31.41 MiB。旧 test 是重复诊断而非新盲测；INT8 完整排序一致率
为 86.35%/88.65%（256/192），未通过完整排序门，不能仅凭速度推荐生产接管。
256 第三轮 p95 为 12.373 ms，未过 12 ms；192 三轮均过 12 ms，三款合并 p95 均未达 8 ms。
分轮、冷状态、模拟回放及质量详见 [`lm/reports/GRU_V2_REPORT_2027-01-01.md`](lm/reports/GRU_V2_REPORT_2027-01-01.md)。

此前 [v2.1.0-experimental](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.1.0-experimental)
提供 **GRU256、GRU192、GRU320 三款独立 INT8 ONNX 实验成品包**，以及可复用训练工具。
256 是 tune 选定的研究折中，192 较轻，320 供参考；完整排序量化门仍未通过，不作为生产推荐。
[成品包用法](lm/PRETRAINED_GUIDE.md) / [English](lm/PRETRAINED_GUIDE_en.md) 给出原生 Debug 最小评分示例、接口和运行库准备步骤。

正式 CE 原句来自 AISHELL-1 92,510 条、KdConv 46,728 条、CrossWOZ 21,382 条；自产的是候选竞争组，D 教师标签未消费。
AISHELL 发布页、镜像元数据与原发布团队均明示 Apache-2.0；历史转写、重建 intake 与冻结 CE 的哈希链已核对。
`aishell_dev` 是本项目自定义说话人池的历史名字，**不是官方 dev 划分**；未保留原始 tgz 是追溯局限，不是已核验官方归档的声明。
5483 项字符映射是 v1 包及官方 MiniRBT 词表的有序子集，不是整个混合词典。语料、字符映射与自训练权重的授权分别说明于
[分发审计](lm/DISTRIBUTION_AUDIT.md) 和包内 NOTICE / 权重许可文件，不能从数据许可替权重选择许可。
公开成品不含语料、聊天记录、Qwen、原始日志、运行库或失败 D；旧 [v2.0.1 源码预发布](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.0.1-experimental) 保持原样。

最小原创样例（无需历史语料或预训练模型）：

```sh
python3 -m venv .venv
.venv/bin/pip install -r lm/training/requirements.txt
.venv/bin/python -m lm.training.smoke --output runs/cpu-smoke
```

完整命令和 ONNX 接口见[训练指南](lm/TRAINING_GUIDE.md)，私有运行时修复和实际验证范围见
[源码验证记录](lm/reports/SOURCE_VALIDATION_2027-01-01.md)。此命令只做低成本 CPU 样例训练，不复现历史正式模型。

旧版 v1.0.0 是轻量级、**非 LLM**、按上游许可分发的中文输入法端侧神经重排器（已在 `rime-lince-android` 中完成真机验证）；本次 v2 另提供字符 GRU 成品和可复用训练工具，仍属于实验发布。

- **端侧非 LLM**：基于 BERT 家族极小交叉编码器（Cross-Encoder），离线由 `Qwen/Qwen2.5-1.5B`（Apache-2.0，不随包分发）蒸馏得到。
- **体积紧凑，按需下载**：经单字词表裁剪（`21,128 -> 5,483`）与动态 INT8 量化后，压缩包仅 `9.67 MB`（`minirbt-h256`，Apache-2.0）和 `12.93 MB`（`bge-small-zh-v15`，MIT）。
- **ARM64 CPU 毫秒级推理**：骁龙 855 真机（ONNX Runtime `1.21.0`，`batch=5, seq=10`）Top-5 重排 `p50` 仅 `5.0–9.8 ms`。
- **严格零泄漏训练**：仅使用 AISHELL-1 自定义说话人训练池（本地历史名 `dev`，非官方 dev）、KdConv `train`、CrossWOZ `train` 训练。

## 仓库结构

```text
.
├── README.md                  # 中文说明（默认）
├── README_en.md               # 英文说明
├── MODEL_CARD.md              # 模型卡（训练数据、指标、延迟与局限）
├── LICENSE                    # Apache-2.0
├── THIRD_PARTY_NOTICES.md     # 分组件许可声明与归属说明
├── requirements.txt           # 训练 / 导出 / 评测 Python 依赖
├── models/
│   └── manifest.json          # Release 模型包体积、SHA-256 与许可清单
├── results/
│   ├── gm1901_bench.jsonl     # 36 组骁龙 855（GM1901）真机测速原始数据
│   ├── training/              # 7 个已训练模型的评测 JSON（含 l2-h128 日志重建）
│   ├── onnx-export/           # 4 个显式许可模型的 ONNX 导出与 900 例评测报告
│   └── teacher-tune/          # 3 个离线 Qwen2.5 教师在 train-tune 上的报告
├── bench/
│   └── ort_mobile_bench.cpp   # ARM64 ONNX Runtime 延迟 / RSS 测速源码
└── scripts/
    ├── mine_distill_candidates.py     # 零泄漏候选与同音竞争组挖掘
    ├── neural_teacher_score.py        # 离线因果 LM 教师精确打分
    ├── neural_teacher_grid.py         # KV-cache 加速的稠密网格教师打分
    ├── distill_to_lcp1.py             # 蒸馏至轻量静态 LCP1 二进制表
    ├── export_lcp1.py                 # LCP1 编解码与回环校验
    ├── eval_lcp1_offline.py           # 离线 Top-5 LCP1 评测模拟
    ├── train_tiny_reranker.py         # 列表级蒸馏 + 实证联合训练
    ├── export_tiny_reranker_onnx.py   # 词表裁剪 + FP32 / INT8 / INT8-full 导出
    └── test_neural_distill.py         # 单元测试
```

> 所有 `.zip`、`.onnx`、`.pt`、`.bin` 及原始语料均通过 `.gitignore` 排除，不在 Git 中提交；预编译模型包统一通过 **GitHub Releases** 分发。上表为保持不变的 `v1.0.0` 稳定交叉编码器包；`v2.2.0` 的 `u1-lm.bin` 与 `arm_general_u1_kl` ONNX 包见上方 v2.2.0 发布，`v2.1.0-experimental` 的 GRU 成品见 v2 段落。

## 预编译模型包（GitHub Release 资产）

机器可读清单见 [models/manifest.json](models/manifest.json)。

| 压缩包 | 基础模型 | 许可 | 量化方式 | Zip 体积 | Zip SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15-v1.zip` ★ | `BAAI/bge-small-zh-v1.5` | **MIT** | `INT8-full` | `13,557,120` B (12.93 MB) | `d1c8aaa667753229b1d95cb5fdbfb370881b340a7a4193a425485a1d721e822d` |
| `minirbt-h256-v1.zip` ★ | `hfl/minirbt-h256` | **Apache-2.0** | `INT8` (MatMul+Gemm) | `10,140,456` B (9.67 MB) | `a6c1ad6b4cabeea5b68124e164d8935192c346fa03148eafe5b2c39fba78b8ed` |
| `minirbt-h288-v1.zip` | `hfl/minirbt-h288` | **Apache-2.0** | `INT8-full` | `6,816,663` B (6.50 MB) | `409c199c0fc6a9da616bd3dbdfb996f2eed47bf3adf3fc35adf49c6cfcf1a495` |
| `hfl-rbt3-v1.zip` | `hfl/rbt3` | **Apache-2.0** | `INT8-full` | `22,360,832` B (21.32 MB) | `49936d468ac64b8920049c9a2f1252937e3ac652ad09c75eeeec829b8ec020be` |

包内文件校验（`vocab-pruned.txt` 均为 `21,808` B，SHA-256 `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb`）：

- `bge-small-zh-v15-v1.zip`：`model.onnx` `16,025,051` B，SHA-256 `cbc6fce40b47e9c08600a61024748ed9ff30af88e059b6957760115345290d9c`
- `minirbt-h256-v1.zip`：`model.onnx` `11,251,564` B，SHA-256 `873d257c6468647f6b8976a866a2ae2a09a0af02d3398b766e1f44c550e48036`
- `minirbt-h288-v1.zip`：`model.onnx` `8,111,503` B，SHA-256 `ce7512188992dc8343439ae957432f608483c391a6bdd6551662d4617d0ccc44`
- `hfl-rbt3-v1.zip`：`model.onnx` `26,201,294` B，SHA-256 `c53852f808099ccdd73a4bc3ac92e5e606c2151e5af831f425a0848e7ef66fd5`

## 实测基准数据

### 1. 900 例真实 `librime` Top-5 基准

由 `AISHELL-1` (300) + `KdConv+CrossWOZ test` (300) + `KdConv-dev+CrossWOZ-val` (300) 组成，理论 Top-5 上限为 `894/900`。

- **基线 Rime**：`704/900` (`78.22%`)
- **轻量静态 `LCP1`**：`802/900` (`89.11%`, `+98/-0`)
- **`BAAI/bge-small-zh-v1.5`**（`INT8-full`，`12.93 MB` zip）叠加 `LCP1`：
  - `m>=1.0`：`843/900` (`93.67%`, `+45/-4`)
  - `m>=2.0`：`838/900` (`93.11%`, `+37/-1`)
  - `m>=4.0`：`822/900` (`91.33%`, `+20/-0`)
- **`hfl/minirbt-h256`**（`INT8`，`9.67 MB` zip）叠加 `LCP1`：
  - `m>=2.0`：`829/900` (`92.11%`, `+30/-3`)
  - `m>=3.0`：`821/900` (`91.22%`, `+20/-1`)

### 2. 骁龙 855 真机延迟与内存（`GM1901`, `arm64-v8a`, ORT `1.21.0`, `batch=5, seq=10`）

- **`bge-small-zh-v15`**：冷加载 `163–167 ms`，`p50` `15.7 ms` (1T) / `9.8 ms` (2T) / `6.4 ms` (4T)，1T CPU `15.5 ms`，RSS `+47.5 MB`
- **`minirbt-h256`**：冷加载 `192–237 ms`，`p50` `8.6 ms` (1T) / `6.5 ms` (2T) / `5.0 ms` (4T)，1T CPU `8.5 ms`，RSS `+36.0 MB`

完整 36 组真机原始测速数据见 [results/gm1901_bench.jsonl](results/gm1901_bench.jsonl)。

### 3. 全部已训练模型对比（FP32 PyTorch 检查点）

推荐发布包为 **`bge-small-zh-v15`（MIT）** 与 **`minirbt-h256`（Apache-2.0）**。各模型完整 JSON 见 [results/training/](results/training/)。

> **许可提示**：`uer/*` 仓库未在 Hugging Face 显式声明 license，此处仅收录评测指标作为研究参考，**不建议**直接作为已审查权重对外分发。`l2-h128` 评测 JSON 由训练日志 `task-241.log` 重建。

| 实验 ID | 基础模型 | 许可状态 | 参数量 | `train-tune` | 叠加 `m>=1.0` | 叠加 `m>=2.0` | 叠加 `m>=3.0` | 叠加 `m>=4.0` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15` ★ | `BAAI/bge-small-zh-v1.5` | **MIT** | `23.95M` | `91.33%` | `843/900` (`+46/-5`) | `839/900` (`+38/-1`) | `829/900` (`+28/-1`) | `822/900` (`+20/-0`) |
| `minirbt-h256` ★ | `hfl/minirbt-h256` | **Apache-2.0** | `10.35M` | `88.73%` | `829/900` (`+40/-13`) | `830/900` (`+31/-3`) | `820/900` (`+19/-1`) | `813/900` (`+12/-1`) |
| `minirbt-h288` | `hfl/minirbt-h288` | **Apache-2.0** | `12.31M` | `89.40%` | `828/900` (`+36/-10`) | `825/900` (`+28/-5`) | `821/900` (`+21/-2`) | `816/900` (`+14/-0`) |
| `hfl-rbt3` | `hfl/rbt3` | **Apache-2.0** | `38.48M` | `92.13%` | `840/900` (`+46/-8`) | `839/900` (`+39/-2`) | `835/900` (`+34/-1`) | `823/900` (`+21/-0`) |
| `l4-h512` | `uer/chinese_roberta_L-4_H-512` | HF 未标注许可（仅供参考） | `23.95M` | `91.47%` | `839/900` (`+45/-8`) | `835/900` (`+38/-5`) | `829/900` (`+29/-2`) | `821/900` (`+21/-2`) |
| `l4-h256` | `uer/chinese_roberta_L-4_H-256` | HF 未标注许可（仅供参考） | `8.77M` | `89.57%` | `827/900` (`+39/-14`) | `829/900` (`+34/-7`) | `828/900` (`+28/-2`) | `817/900` (`+15/-0`) |
| `l2-h128` | `uer/chinese_roberta_L-2_H-128` | HF 未标注许可（仅供参考） | `3.18M` | `86.47%` | `819/900` (`+34/-17`) | `816/900` (`+19/-5`) | `812/900` (`+11/-1`) | `805/900` (`+4/-1`) |

### 4. ONNX 导出与量化对比（4 个显式许可模型）

完整导出报告见 [results/onnx-export/](results/onnx-export/)，均已进行单字词表裁剪（`21,128 -> 5,483`）。

| 模型 | 量化版本 | 原始体积 | zlib 压缩后 | 叠加 `m>=2.0`（vs `LCP1`） |
| --- | --- | --- | --- | --- |
| `bge-small-zh-v15` (MIT) | `FP32` | `59.91 MB` | `55.06 MB` | `839/900` (`+38/-1`) |
| `bge-small-zh-v15` (MIT) | `INT8` | `24.07 MB` | `21.49 MB` | `839/900` (`+38/-1`) |
| `bge-small-zh-v15` (MIT) ★ | `INT8-full` | `15.28 MB` | `12.92 MB` | `838/900` (`+37/-1`) |
| `minirbt-h256` (Apache-2.0) | `FP32` | `24.07 MB` | `22.22 MB` | `830/900` (`+31/-3`) |
| `minirbt-h256` (Apache-2.0) ★ | `INT8` | `10.73 MB` | `9.66 MB` | `829/900` (`+30/-3`) |
| `minirbt-h256` (Apache-2.0) | `INT8-full` | `6.34 MB` | `5.29 MB` | `830/900` (`+31/-3`) |
| `minirbt-h288` (Apache-2.0) | `FP32` | `29.59 MB` | `27.35 MB` | `825/900` (`+28/-5`) |
| `minirbt-h288` (Apache-2.0) | `INT8` | `12.68 MB` | `11.43 MB` | `825/900` (`+28/-5`) |
| `minirbt-h288` (Apache-2.0) | `INT8-full` | `7.74 MB` | `6.49 MB` | `825/900` (`+28/-5`) |
| `hfl-rbt3` (Apache-2.0) | `FP32` | `98.77 MB` | `91.58 MB` | `839/900` (`+39/-2`) |
| `hfl-rbt3` (Apache-2.0) | `INT8` | `38.16 MB` | `34.58 MB` | `836/900` (`+34/-0`) |
| `hfl-rbt3` (Apache-2.0) | `INT8-full` | `24.99 MB` | `21.31 MB` | `836/900` (`+35/-1`) |

### 5. 离线蒸馏教师对比（内部 `train-tune` 3,000 组）

完整报告见 [results/teacher-tune/](results/teacher-tune/)。词典权重 Top-1 基线为 `2359/3000`（`78.63%`）。

| 教师模型（Apache-2.0，仅离线使用） | `alpha=0.0` Top-1 | 报告 |
| --- | --- | --- |
| `Qwen/Qwen2.5-0.5B-Instruct` | `2667/3000` (`88.90%`) | [qwen05b-period.json](results/teacher-tune/qwen05b-period.json) |
| `Qwen/Qwen2.5-0.5B` | `2672/3000` (`89.07%`) | [qwen05b-base-period.json](results/teacher-tune/qwen05b-base-period.json) |
| `Qwen/Qwen2.5-1.5B`（最终选用） | `2686/3000` (`89.53%`) | [qwen15b-base-period.json](results/teacher-tune/qwen15b-base-period.json) |

## ONNX 接入协议

- **输入**：
  - `input_ids`：`int64`，形状 `[batch, seq]`
  - `attention_mask`：`int64`，形状 `[batch, seq]`
  - `token_type_ids`：`int64`，形状 `[batch, seq]`
- **输出**：
  - `score`：`float32`，形状 `[batch]`
- **分词规则**：
  - `[CLS] + trailing(context, 16) + [SEP] + candidate(<=6) + [SEP]`
  - `token_type_ids`：前半（含两个边界 `[CLS]` 与中间 `[SEP]`）为 `0`，候选词与末尾 `[SEP]` 为 `1`
  - 使用包内 `vocab-pruned.txt` 逐字查表（行号即 token ID，未登录字映射到 `[UNK]=1`）
- **特殊 token ID**：
  - `[PAD]=0`、`[UNK]=1`、`[CLS]=2`、`[SEP]=3`、`[MASK]=4`
- **重排策略（务必按需使用）**：
  - **仅在同字长候选间比较**（建议按 Unicode 码点长度对齐，与 `top1` 字数相同）
  - 默认重排阈值：`bestScore - top1Score >= 2.0`
  - 分数平局时保持输入法原顺序
  - **不要作为全局无条件主链重排器**，参见下方[日用实测发现与按需使用原则](#日用实测发现与按需使用原则)

## 日用实测发现与按需使用原则

离线基准（900 例同音竞争组）中的 Top-1 显著提升，并不等价于真实高频日用体验的正收益。结合 `rime-lince-android` 日用反馈与架构复盘（当底座已启用 `qwen-zh-hans.gram` + `translator/contextual_suggestions: true` 时），这类双向语义交叉编码器模型**必须按需使用**，而不适合全局接管每次击键的候选排序：

1. **候选抖动破坏盲打肌肉记忆**：强上下文敏感度会让同一拼音在不同上文下漂移，一旦把原本稳居首选的高频词误挤下去，用户就会失去无意识盲打信心。
2. **与强整句语法模型目标错位**：在“2～4 字分节上屏 + `contextual_suggestions`”打法下，`librime-octagram`（`qwen-zh-hans.gram`）已经在解码期吃掉了绝大多数局部接龙红利；双向交叉编码器偏重主题语义相关，面对虚词、副词和口语骨架词时容易帮倒忙。
3. **非对称体验惩罚**：误杀一个原本正确的首选带来的挫败感，远大于救回一次冷门同音词的收益。
4. **异构候选与长度偏置风险**：运行时候选池混杂整句、局部短词和纠错派生词，若不在等长组内隔离竞争，短词或半截词可能越级篡位。
5. **异步改位与尾延迟风险**：先渲染原序、再异步重排，若缺少硬超时熔断和稳定帧门控，容易在用户准备按键瞬间发生候选跳变导致误选。

**推荐接入定位（按需触发，而非默认常驻）**：

- **低熵/高频场景直接 Bypass**：1～2 字短词、高频功能词以及常规引擎分差悬殊的结果直接跳过神经重排。
- **仅作窄缝兜底**：只在明确的低置信度平局、远距离跨句主题消歧（超出 grammar 的 n-gram 窗口）或纠错分支下按需触发，并严格限制在等长候选组内竞争。
- **强护栏与延迟熔断**：保留保守翻转阈值（`bestScore - top1Score >= 2.0` 或更高）、设定硬超时直接丢弃超时结果，严禁在候选渲染完成后异步抢位。
- **产品默认策略**：当目标输入法已具备强静态语法模型（如 `qwen-zh-hans.gram`）时，建议将本类 ONNX 重排器定位为可选实验能力或离线基准，而不作为默认开启的常驻依赖。

> 注：以上为实测日用体验与工程架构复盘结论；仓库中 `900` 例基准与 `GM1901` 延迟数据仍反映离线/微基准条件下的真实测量结果。

## 复现训练与导出流程

安装依赖：

```bash
pip install -r requirements.txt
```

1. **挖掘零泄漏同音竞争组**（AISHELL-1 自定义训练池、KdConv train、CrossWOZ train + `rime/rime-lince` 词典）：

   ```bash
   python3 scripts/mine_distill_candidates.py \
     --aishell-intake /path/to/aishell_intake.tsv \
     --kdconv-train /path/to/film_train.json \
     --kdconv-train /path/to/music_train.json \
     --kdconv-train /path/to/travel_train.json \
     --crosswoz-train-zip /path/to/crosswoz_train.json.zip \
     --dict /path/to/base.dict.yaml \
     --dict /path/to/ext.dict.yaml \
     --output-dir runs/distill
   ```

2. **离线教师打分**（`Qwen/Qwen2.5-1.5B`，Apache-2.0）：

   ```bash
   python3 scripts/neural_teacher_score.py \
     --model Qwen/Qwen2.5-1.5B \
     --prefix-mode period \
     --distill-dir runs/distill \
     --output-dir runs/teacher \
     --mode observed

   python3 scripts/neural_teacher_grid.py \
     --model Qwen/Qwen2.5-1.5B \
     --prefix-mode period \
     --distill-dir runs/distill \
     --observed-scores runs/teacher/observed_scores.jsonl \
     --output runs/teacher/expanded_scores.jsonl
   ```

3. **训练轻量交叉编码器**：

   ```bash
   python3 scripts/train_tiny_reranker.py \
     --model BAAI/bge-small-zh-v1.5 \
     --distill-dir runs/distill \
     --obs-scores runs/teacher/observed_scores.jsonl \
     --exp-scores runs/teacher/expanded_scores.jsonl \
     --output-dir runs/bge-small-zh-v15
   ```

4. **导出词表裁剪的 FP32 / INT8 / INT8-full ONNX**：

   ```bash
   python3 scripts/export_tiny_reranker_onnx.py \
     --model-name BAAI/bge-small-zh-v1.5 \
     --ckpt-dir runs/bge-small-zh-v15 \
     --out-dir runs/bge-small-zh-v15-onnx \
     --dict /path/to/base.dict.yaml \
     --dict /path/to/ext.dict.yaml
   ```

5. **运行单元测试**：

   ```bash
   python3 -m unittest discover -s scripts -p "test_*.py" -v
   ```

6. **编译并运行 ARM64 测速程序**（需 ONNX Runtime C++ 头文件与动态库）：

   ```bash
   clang++ -O3 -std=c++17 bench/ort_mobile_bench.cpp \
     -I/path/to/ort/include -L/path/to/ort/lib -lonnxruntime \
     -o ort_mobile_bench
   ./ort_mobile_bench model.onnx 2 5 10 200 20
   ```

## 许可说明

- 仓库文档、清单与配置：**Apache-2.0**（见 [LICENSE](LICENSE)）。
- `scripts/` 下迁移的脚本保留原文件头 `# SPDX-License-Identifier: LGPL-2.1-or-later`。
- 预编译模型包保留各自上游许可（`bge-small-zh-v15` 为 **MIT**，`minirbt-h256` 为 **Apache-2.0**）。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
