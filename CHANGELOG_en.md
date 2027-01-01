# Changelog

## v2.0.0-experimental — 2027-01-01

- The repository was renamed to [`LIPiston/lince-ime-models`](https://github.com/LIPiston/lince-ime-models); history, tags, issues, and earlier releases remain in place.
- Added a reusable character-GRU training pipeline in [`lm/training/`](lm/training/): explicit input conversion, group-disjoint train/tune/test splits, vocabulary generation/loading, GRU192/256/320 training, top1/3/8 evaluation, tune-only calibration, INT8 ONNX export, and score/ranking verification.
- Added an original micro sample and a CPU smoke command. The training guides explain how to replace the data with an authorized corpus, dependencies, and the runtime interface.
- Added a public GRU v2 experiment summary with OnePlus 7 standalone scorer latency, RSS, old-test diagnostic quality, the failed full-INT8 ranking gate, and simulated cache replay limits.
- The mixed-source vocabulary and corpora used by this experiment do not have sufficiently clear public redistribution grounds, so this version contains no GRU weights, training data, Qwen weights, failed D artifacts, or raw logs.

## v1.0.0 — 2026-12-26

The previous stable model bundles remain unchanged at the [v1.0.0 Release](https://github.com/LIPiston/lince-ime-models/releases/tag/v1.0.0).
