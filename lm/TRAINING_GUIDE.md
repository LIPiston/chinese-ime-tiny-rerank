# 字符 GRU 训练指南

本指南面向希望用**自己获准使用的语料**重新训练端侧中文输入法候选重排器的开发者。入口是 [`training/pipeline.py`](training/pipeline.py)，它只读取命令行明确指定的文件；不会扫描相邻仓库、模型缓存、用户目录或设备数据。

## 模型用途

这是一个三层字符级因果 GRU 重排器。它对输入法已经产生的候选全集逐候选计算 `log P(candidate | context)`，再由调用方按需补充候选排序。它不是聊天模型、生成式输入法、`.gram` 生成器或 APK，也不能单独产生拼音候选。生产接入仍需保留输入法原候选和现有 `.gram`，建议只在低置信度时触发，并设置硬超时；独立 scorer 的耗时不等于端到端输入法耗时。

可用宽度是 `192`、`256`、`320`。`256` 是本轮实验的首选平衡点，`192` 是更小的速度对照，`320` 是参考基线。宽度选择只应在 train/tune 决定，冻结后再评测 test。

## 依赖与硬件

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r lm/training/requirements.txt
```

CPU 可运行样例和小规模调试。正式训练建议 Linux、Python 3.10+、PyTorch 2.1+；RTX 5060 级别 GPU 可用于本仓同预算实验。导出和验证需要 `onnx`、`onnxruntime`。CUDA 版 PyTorch 需按 PyTorch 官方说明安装，不能把本机 CUDA 环境写进数据清单。

## 输入格式

输入是 UTF-8 JSONL（也接受 JSON 数组和 `.json.gz`），每行至少有：

```json
{"group_id":"speaker-12/dialogue-3","speaker":"speaker-12","dialogue_id":"dialogue-3","context":"今天的天气","target":"很好","candidates":["很好","好看","好喝"]}
```

`speaker` 和 `dialogue_id` 用于审计；`group_id` 必须标识完整说话人或完整对话，防止同一说话人/对话跨 split 泄漏。`context` 是已上文，`target` 是金标准候选，`candidates` 是候选全集；若没有候选列表，转换器会只保留 target，训练仍可运行但无法做候选排序评测。不要放入用户输入、聊天导出或未经许可的语料。

## 从自己的数据准备 split 和词表

整组按稳定 SHA-256 分到 train/tune/test，任何同一 `group_id` 不会跨 split。词表默认只从 train split 的显式记录派生，并固定 `<pad> <unk> <bos>` 前三项；也可用自己生成并审计过的 `vocab.txt`。

```bash
python3 -m lm.training.pipeline prepare \
  --input /path/to/approved.jsonl \
  --output runs/example-data \
  --test-percent 10 --tune-percent 10 \
  --seed my-corpus-v1
```

命令输出 `train.jsonl`、`tune.jsonl`、`test.jsonl`、`vocab.txt` 和 `manifest.json`。检查 manifest 中的源文件 SHA、分区数量和词表 SHA 后再训练。相同来源的同一说话人/对话必须使用相同 `group_id`；若语料本身没有分组标识，应先在外部转换为上述格式，而不是以每行作为独立组。

## 训练 192/256/320

下面是低成本 CPU 冒烟；正式训练把 `--steps` 调到预先冻结的预算，并把 `--device cuda` 设为可用 GPU。每个宽度用不同输出目录，避免覆盖检查点。

```bash
python3 -m lm.training.pipeline train \
  --data runs/example-data --output runs/gru256 \
  --width 256 --steps 12000 --batch-size 64 \
  --seed 20270101 --device cuda --threads 4

python3 -m lm.training.pipeline train --data runs/example-data --output runs/gru192 \
  --width 192 --steps 12000 --batch-size 64 --seed 20270101 --device cuda
python3 -m lm.training.pipeline train --data runs/example-data --output runs/gru320 \
  --width 320 --steps 12000 --batch-size 64 --seed 20270101 --device cuda
```

训练只用 train，按 tune 字符交叉熵选择 `best.pt`；`training.json` 记录 seed、宽度、步数、参数量、最佳 step 和词表绑定。相同实验比较宽度时保持 seed、batch、优化器、dropout、字符预算和 tune 规则一致。

## 评测、校准和导出

先在 tune 上生成分数并拟合校准；冻结校准后才在 test 上运行一次最终评测。阈值不得从 test 重新拟合。

```bash
python3 -m lm.training.pipeline evaluate --data runs/example-data \
  --checkpoint runs/gru256/best.pt --split tune \
  --output runs/gru256/tune.scores.jsonl
python3 -m lm.training.pipeline calibrate --scores runs/gru256/tune.scores.jsonl \
  --output runs/gru256/calibration.json
python3 -m lm.training.pipeline evaluate --data runs/example-data \
  --checkpoint runs/gru256/best.pt --split test \
  --output runs/gru256/test.scores.jsonl
python3 -m lm.training.pipeline export --data runs/example-data \
  --checkpoint runs/gru256/best.pt --output runs/gru256-onnx
python3 -m lm.training.pipeline verify --data runs/example-data \
  --checkpoint runs/gru256/best.pt --onnx runs/gru256-onnx/model-int8.onnx \
  --split tune --output runs/gru256-onnx/verify.json
```

导出目录包含 FP32 `model-fp32.onnx`、动态 per-channel QInt8 `model-int8.onnx` 和 `export.json`。验证会报告逐候选分数最大差、平均差和完整排序一致率；量化后排序门失败时应保留 FP32/INT8 对照并继续使用 `.gram` 护栏，不能只凭 top1 一致就宣称等价。

## 运行时接口

ONNX 图是单步递归图：`ids` 为 `int64[batch]`，`state` 为 `float32[3,batch,width]`；输出 `logp` 为 `float32[batch,vocab]`，`next_state` 为同形 state。调用方先以 `<bos>` 和 context 逐字推进 state，再对每个完整候选逐字累加其对应 `logp`。候选顺序、上下文和计时边界必须与基线相同；不能用缓存整组结果冒充加速。模型本身不保存跨按键状态，跨按键复用必须由调用方按候选 frontier 和上下文失效条件维护。

## 数据与许可

样例 JSONL 和 `lm/training/` 工具由本仓 Apache-2.0 覆盖。正式训练语料、词表及派生权重必须由训练者逐项确认可使用和可再分发；本仓实验使用的 AISHELL/KdConv/CrossWOZ 及 `rime-lince` 混合词典来源不随代码发布，且本轮没有足够依据公开分发 GRU 权重。因此本 Release 只发布可复用代码、样例和文档，不发布训练语料、缓存、Qwen 权重或实验 GRU 权重。
