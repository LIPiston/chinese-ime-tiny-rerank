# Changelog

## v2.1.0-experimental — 2027-01-02

- Publish actual independent GRU256/192/320 INT8 model bundles plus source tools; owner explicitly grants Apache-2.0 for these weights only, retaining separate map/tool notices.
- Resolve AISHELL publisher/license and transcript-to-intake provenance; correct local aishell_dev to a custom speaker pool, not official dev. Missing original tgz remains a traceability limitation, not a distribution ban.
- Add manifest-checked text-to-native frontier inference, reproducible packaging, bilingual model-bundle guides and complete license texts; no training data, Qwen, raw logs or runtime libraries.
- Preserve all experimental quality/latency caveats: failed INT8 full-ranking gate, reused proxy test, round3 GRU256 over12ms, replay/cold/end-to-end distinctions; old releases/tags and stable Latest unchanged.


## v2.0.1-experimental — 2027-01-02

- Completed portable training/inference/graph optimization/Debug native tools and bilingual guides. The v2.0.0 tag is preserved; the new prerelease ships source tools only.
- Fixed libonnxruntime.so.1 resolution by validating DT_NEEDED, SONAME, architecture, version and actual API compatibility, using only a private ignored symlink directory and process-local search path.
- All three widths completed original-sample CPU training/evaluation/calibration/export/unpacked inference; native checks resumed separately after the preserved loader interruption. No formal model retraining.
- Added per-round/pooled phone metrics, cold-process/replay distinctions and old-test limits; corrected the false 8ms claim for192. Full INT8 ranking gate still fails.
- Audited160620 CE rows and the5483-character map; corrected wholly-original-corpus/mixed-dictionary claims and separated Apache/LGPL source licenses.
- All three weight uploads await AISHELL wording and historical intake/source binding checks. The [audit](lm/DISTRIBUTION_AUDIT.md) separates training, data, character selection and weights. Stable v1 Latest/assets remain unchanged.

## v2.0.0-experimental — 2027-01-01

- The repository was renamed to [`LIPiston/lince-ime-models`](https://github.com/LIPiston/lince-ime-models); history, tags, issues, and earlier releases remain in place.
- Added a reusable character-GRU training pipeline in [`lm/training/`](lm/training/): explicit input conversion, group-disjoint train/tune/test splits, vocabulary generation/loading, GRU192/256/320 training, top1/3/8 evaluation, tune-only calibration, INT8 ONNX export, and score/ranking verification.
- Added an original micro sample and a CPU smoke command. The training guides explain how to replace the data with an authorized corpus, dependencies, and the runtime interface.
- Added a public GRU v2 experiment summary with OnePlus 7 standalone scorer latency, RSS, old-test diagnostic quality, the failed full-INT8 ranking gate, and simulated cache replay limits.
- No GitHub Release was created for this initial tag; v2.0.1 corrects its broad vocabulary-license wording. No GRU weights, training data, Qwen weights, failed D artifacts, or raw logs.

## v1.0.0 — 2026-12-26

The previous stable model bundles remain unchanged at the [v1.0.0 Release](https://github.com/LIPiston/lince-ime-models/releases/tag/v1.0.0).
