# Character GRU training guide

This guide is for developers who want to retrain the on-device Chinese IME candidate reranker with data they are authorized to use. The entry point is [`training/pipeline.py`](training/pipeline.py). It reads only explicitly supplied paths and never discovers sibling repositories, model caches, user directories, or device data.

## What the model does

The model is a three-layer character-level causal GRU. It scores the candidate set already produced by an IME with `log P(candidate | context)` so the caller can optionally rerank it. It is not a chat model, generator, `.gram` compiler, or APK, and it cannot produce pinyin candidates on its own. Keep the original candidates and any existing `.gram`; trigger this scorer only for low-confidence cases with a hard timeout. Standalone scorer latency is not end-to-end IME latency.

Supported widths are `192`, `256`, and `320`. `256` is the preferred balance from this experiment, `192` is the smaller speed comparison, and `320` is a reference baseline. Choose a width on train/tune only, then freeze it before evaluating test.

## Dependencies and hardware

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r lm/training/requirements.txt
```

The sample and short debug run work on CPU. Full training is intended for Linux, Python 3.10+, and PyTorch 2.1+; an RTX 5060-class GPU is suitable for the budget used in this repository. Export and verification require `onnx` and `onnxruntime`. Install a CUDA PyTorch build according to the official PyTorch instructions; do not encode a machine-specific CUDA path in a manifest.

## Input format

Input is UTF-8 JSONL (JSON arrays and `.json.gz` are also accepted):

```json
{"group_id":"speaker-12/dialogue-3","speaker":"speaker-12","dialogue_id":"dialogue-3","context":"今天的天气","target":"很好","candidates":["很好","好看","好喝"]}
```

`speaker` and `dialogue_id` are audit fields. `group_id` must identify a complete speaker or dialogue so the same unit cannot leak across splits. `context` is preceding text, `target` is the gold candidate, and `candidates` is the complete candidate set. If candidates are omitted, the converter keeps only the target; training still works but candidate ranking cannot be evaluated. Do not include user input, chat exports, or data without redistribution permission.

## Prepare splits and vocabulary

Whole groups are assigned to train/tune/test by stable SHA-256. The default vocabulary is derived from the train split only and reserves `<pad> <unk> <bos>` as its first three entries. You may provide an audited `vocab.txt` instead.

```bash
python3 -m lm.training.pipeline prepare \
  --input /path/to/approved.jsonl \
  --output runs/example-data \
  --test-percent 10 --tune-percent 10 \
  --seed my-corpus-v1
```

The command writes `train.jsonl`, `tune.jsonl`, `test.jsonl`, `vocab.txt`, and `manifest.json`. Check the source digest, partition counts, and vocabulary digest before training. Every row from one speaker/dialogue must use one `group_id`; if the source has no grouping, convert it first instead of treating every row as an independent group.

## Train 192/256/320

The following is a low-cost CPU smoke run. For a full run, use the predeclared step budget and set `--device cuda` when a GPU is available. Give every width its own output directory.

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

Training reads train only and selects `best.pt` by tune character cross-entropy. `training.json` records the seed, width, steps, parameter count, best step, and vocabulary binding. Keep seed, batch size, optimizer, dropout, character budget, and tune rule fixed when comparing widths.

## Evaluate, calibrate, export

Generate scores on tune and fit calibration there; freeze the calibration before the one final test evaluation. Never refit thresholds on test.

```bash
python3 -m lm.training.pipeline evaluate --data runs/example-data \
  --checkpoint runs/gru256/best.pt --split tune --output runs/gru256/tune.scores.jsonl
python3 -m lm.training.pipeline calibrate --scores runs/gru256/tune.scores.jsonl \
  --output runs/gru256/calibration.json
python3 -m lm.training.pipeline evaluate --data runs/example-data \
  --checkpoint runs/gru256/best.pt --split test --output runs/gru256/test.scores.jsonl
python3 -m lm.training.pipeline export --data runs/example-data \
  --checkpoint runs/gru256/best.pt --output runs/gru256-onnx
python3 -m lm.training.pipeline verify --data runs/example-data \
  --checkpoint runs/gru256/best.pt --onnx runs/gru256-onnx/model-int8.onnx \
  --split tune --output runs/gru256-onnx/verify.json
```

The export directory contains FP32 `model-fp32.onnx`, dynamic per-channel QInt8 `model-int8.onnx`, and `export.json`. Verification reports maximum/mean per-candidate score differences and full-ranking agreement. If the quantized ranking gate fails, retain the FP32/INT8 comparison and the `.gram` guardrail; top1 agreement alone does not establish equivalence.

## Runtime interface

The ONNX graph is a single recurrent step: `ids` is `int64[batch]`, `state` is `float32[3,batch,width]`; outputs are `logp` `float32[batch,vocab]` and `next_state` with the same state shape. Advance through `<bos>` and context one character at a time, then sum the selected `logp` entries for each complete candidate. Keep candidate order, context, and timing boundaries identical to the baseline. Do not claim a speedup by caching an entire result set. Cross-key prefix reuse belongs in the caller and must invalidate on frontier or context changes.

## Data and licensing

The sample JSONL and `lm/training/` tools are covered by this repository's Apache-2.0 license. A trainer must separately confirm use and redistribution rights for every corpus, vocabulary source, and derived weight. The corpora and mixed `rime-lince` vocabulary used in the local experiment are not included, and this release does not have sufficient evidence to redistribute the resulting GRU weights. This release therefore contains reusable code, a sample, and documentation only; it excludes corpora, caches, Qwen weights, and experiment GRU weights.
