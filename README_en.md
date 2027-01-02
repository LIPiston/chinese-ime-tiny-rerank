# lince-ime-models

[中文](README.md) | **English**

This repository was renamed from `chinese-ime-tiny-rerank`; its GitHub URL is
[LIPiston/lince-ime-models](https://github.com/LIPiston/lince-ime-models). The old
`v1.0.0` stable bundles remain unchanged. The latest release is `v2.2.0` with
`arm_general_u1_kl` (see below); the character-GRU training tools, earlier
experimental bundles and summary are described in the v2 section.

## v2.2.0 release: U1 pure-C++ character GRU (`arm_general_u1_kl`)

[v2.2.0](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.2.0) (current
Latest) publishes the frozen-selected `P1D-v4` `arm_general_u1_kl` GRU256 INT8
model. Full measurements and limits:
[`lm/reports/U1_V4_REPORT_2027-01-02.md`](lm/reports/U1_V4_REPORT_2027-01-02.md).

| Asset | Content | Size | SHA-256 |
| --- | --- | ---: | --- |
| `u1-lm.bin` | `RLU1` format, pure C++ inference, **no ONNX Runtime needed**; place at app-private `files/scored-lm/u1-lm.bin` in `rime-lince-android` (not bundled in the APK) | `4,151,924` B | `4ca5ee2d8e2b9c6e5f09e3dce394b7dc05561edfa588a515795c557df6c71b9d` |
| `u1-lm.bin.manifest.json` | `RLU1` header and four-graph source hashes | `1,446` B | `82a4229c427d9c242cbaa88f514c0ab23b658951388cced878be0be9ba173b10` |
| `arm_general_u1_kl-gru256-int8-onnx-v2.2.0.zip` | `step-int8.onnx`, four `graphs/`, `vocab-pruned.txt`, `export.json`, `LICENSE`, `NOTICE.md`, inner `SHA256SUMS` | `7,242,461` B | `e22dde015ab912aec8dea0cfd2bfc4184ffb31b8bc977f39354895d98834265f` |
| `SHA256SUMS` | Checksums of the three assets above | `278` B | — |

The model is a 3-layer character GRU256 (hidden 256, 5,483-entry character map,
BOS=2) warm-started from this project's v2.1.0 self-trained GRU256. On the
18,000-sentence / 54,000-row training set it used Stage A character CE + teacher
KL + U1 listwise CE (`beta=1.00, lambda_edit=2.0`); after freezing, only `v4_tune`
selected the `zero_broken` tier (`beta=0.1, lambda=0.5`).

New untouched blind set `v4_blind_eval` (1,000 sentences x 3 = 3,000 rows, 500
general + 500 dialogue, zero overlap with prior corpora, single post-freeze pass):

| Configuration | top1 | top3 | top8 | typo_top1 | clean fixed/broken/net |
| --- | ---: | ---: | ---: | ---: | --- |
| `.gram` baseline | `1505` (50.2%) | `1778` | `1882` | `883` | 0/0/+0 |
| **`arm_general_u1_kl` INT8 `zero_broken` (beta=0.1, lambda=0.5)** | **`1521` (50.7%)** | **`1841`** | **`1995`** | **`893`** | **6/0/+6** |
| `arm_general_u1_kl` INT8 `clean_safe_max` (beta=0.25, lambda=0.5) | `1537` (51.2%) | `1852` | `1988` | `915` | 5/5/0 |

- Versus `.gram`: top1 `+16`, top3 `+63`, top8 `+113`; general `+5` (812->817), dialogue `+11` (693->704); clean rows: 6 fixed, 0 broken.
- Old out-of-domain benchmarks (`zero_broken`, diagnostics only, not new blind): `heldout-v7` 213->214, `short` 23->22, `multi` 21->22, post-unblinded `lattice` 125->124 (top8 +6).
- OnePlus 7 pure C++ (`scored-lm.cpp`, Debug, zero ORT): 13.7 ms cold load, RSS `+4,376 KB` (~`+4.3 MiB`), 56 queries p50 5.25 ms / p95 14.11 ms / max 20.28 ms (one 20 ms budget atomic fallback, `invalid=0`, no crash/ANR).
- **Limits**: raw `Sentence` accuracy `34.1%` still trails `.gram` `44.6%` and `Qwen2.5-1.5B` `59.4%`; the blind gain comes from U1 listwise training and candidate routing. C++ vs ORT shows quantization-boundary differences (mean `0.00057` nats, max `0.0349`; 3,000/3,000 blind candidate menus agree). `T1/T2/T4` probes were not flipped. `u1-lm.bin` is an optional side-loaded experimental model, not bundled in the `rime-lince-android` APK.
- **License and provenance**: self-trained weights Apache-2.0; corpora `wikimedia/wikipedia` `20231101.zh` (CC-BY-SA-3.0 / GFDL), `silver/lccc` (MIT), AISHELL-1 custom speaker pool (Apache-2.0, not the official dev split), CrossWOZ (Apache-2.0), KdConv (Apache-2.0 per upstream repository root LICENSE); offline teacher `Qwen/Qwen2.5-1.5B` (Apache-2.0, not redistributed); the character map is a 5,483-entry ordered subset of the official MiniRBT vocabulary; no corpora, chat logs, Qwen weights or runtime libraries are bundled. See [THIRD_PARTY_NOTICES_en.md](THIRD_PARTY_NOTICES_en.md).

## v2 tools and experimental bundles

[`lm/training/`](lm/training/) provides path-configurable corpus conversion,
`group_id`-disjoint train/tune/test splits, vocabulary generation/loading,
GRU192/256/320 training, top1/3/8 evaluation, tune-only calibration, dynamic INT8
ONNX export, and score/full-ranking verification. See the
[Chinese training guide](lm/TRAINING_GUIDE.md) / [English guide](lm/TRAINING_GUIDE_en.md)
for the input format and replacement-corpus workflow.

The GRU is a character-level scorer for the complete candidate set already made by
the IME. It is not a chat model, generator, Rime `.gram`, APK, or pinyin candidate
generator. Keep `qwen-zh-hans.gram` and trigger the model only in a narrow
low-confidence path. On OnePlus 7, standalone full-candidate-group merged
p95 was 11.923/9.802/14.648 ms (256/192/320), with RSS deltas 28.48/26.61/31.41 MiB.
The old test is a repeated diagnostic rather than a new blind test; full INT8 ranking
agreement was 86.35%/88.65% (256/192), below the full-ranking gate. Speed alone does
not justify production takeover. GRU256 round 3 was 12.373 ms, above 12 ms; GRU192 passed 12 ms in all three rounds. None reached a pooled p95 of 8 ms. See the public summary at
[`lm/reports/GRU_V2_REPORT_2027-01-01.md`](lm/reports/GRU_V2_REPORT_2027-01-01.md).

The earlier [v2.1.0-experimental](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.1.0-experimental)
supplies **three independent GRU256/192/320 INT8 ONNX experimental model bundles** plus reusable training tools.
256 is the tune-selected research balance, 192 is lighter, and 320 is a reference. The full-ranking quantization gate still fails, so these are not production recommendations.
The [model-bundle guide](lm/PRETRAINED_GUIDE_en.md) / [中文](lm/PRETRAINED_GUIDE.md) gives a working native Debug example, interfaces and private-runtime setup.

The real CE corpus contains 92,510 AISHELL-1, 46,728 KdConv and 21,382 CrossWOZ rows; competition groups were synthesized, while rejected D labels were not consumed.
OpenSLR, its metadata mirror and the original AISHELL authors explicitly state Apache-2.0. The transcript, reconstructed intake and frozen CE hashes are now bound.
`aishell_dev` is a historical name for this project's custom speaker pool, **not the official dev split**. The original tgz is unavailable; no official-archive verification is claimed.
The 5,483-token map is an ordered subset of the official MiniRBT vocabulary reused from v1, not a mixed-dictionary copy. Corpus, map and self-trained-weight rights are treated separately in the
[distribution audit](lm/DISTRIBUTION_AUDIT.md) and bundled NOTICE / weight-license files; a data license does not choose the weight license.
No corpora, chat records, Qwen, raw logs, runtime libraries or failed D artifacts are included. The earlier [v2.0.1 source prerelease](https://github.com/LIPiston/lince-ime-models/releases/tag/v2.0.1-experimental) is preserved.

Minimal original sample (no historical corpus or pretrained model required):

```sh
python3 -m venv .venv
.venv/bin/pip install -r lm/training/requirements.txt
.venv/bin/python -m lm.training.smoke --output runs/cpu-smoke
```

See the [training guide](lm/TRAINING_GUIDE_en.md) for exact commands/interfaces and the
[source-validation record](lm/reports/SOURCE_VALIDATION_2027-01-01.md) for the private
runtime fix and tested scope. This is a low-cost CPU sample, not a reproduction of historical weights.

The following historical v1 section describes the unchanged stable cross-encoder bundles.

- **No LLM on device**: tiny BERT-family cross-encoders distilled offline from `Qwen/Qwen2.5-1.5B` (Apache-2.0, teacher not distributed).
- **Compact & downloadable**: `9.67 MB` (`minirbt-h256`, Apache-2.0) and `12.93 MB` (`bge-small-zh-v15`, MIT) zip bundles after single-character vocabulary pruning (`21,128 -> 5,483`) and dynamic INT8 quantization.
- **Fast on ARM64 CPU**: `5.0–9.8 ms` p50 latency per Top-5 rerank on Snapdragon 855 (`ort_mobile_bench.cpp`, ONNX Runtime `1.21.0`).
- **Zero-leakage training**: trained on a custom AISHELL-1 speaker pool (historically called dev, not the official dev split) and KdConv/CrossWOZ train.

## Repository Layout

```text
.
├── README.md                  # Chinese README (default)
├── README_en.md               # English README
├── MODEL_CARD.md              # Detailed training, data, accuracy, latency, and limits
├── LICENSE                    # Apache-2.0
├── THIRD_PARTY_NOTICES.md     # Component-level licenses and attributions
├── requirements.txt           # Python dependencies for training/export/eval
├── models/
│   └── manifest.json          # Release bundle sizes, SHA-256 digests, and licenses
├── results/
│   ├── gm1901_bench.jsonl     # 36 ARM64 (Snapdragon 855) real-device benchmark records
│   ├── training/              # Training & 900-case eval JSONs (7 models, incl. l2-h128)
│   ├── onnx-export/           # FP32 / INT8 / INT8-full export & eval reports (4 models)
│   └── teacher-tune/          # Offline Qwen2.5 teacher eval on 3,000 train-tune groups
├── bench/
│   └── ort_mobile_bench.cpp   # ARM64 ONNX Runtime latency/RSS benchmark source
└── scripts/
    ├── mine_distill_candidates.py     # Zero-leakage candidate & group miner
    ├── neural_teacher_score.py        # Exact offline causal LM teacher scorer
    ├── neural_teacher_grid.py         # KV-cached dense grid teacher scorer
    ├── distill_to_lcp1.py             # Distill teacher scores into static LCP1 binary
    ├── export_lcp1.py                 # LCP1 encoder/decoder + round-trip check
    ├── eval_lcp1_offline.py           # Offline Top-5 LCP1 evaluator
    ├── train_tiny_reranker.py         # Listwise KD + empirical trainer
    ├── export_tiny_reranker_onnx.py   # Vocab pruning + FP32/INT8/INT8-full ONNX export
    └── test_neural_distill.py         # Unit tests
```

> Release archives (`.zip`), `.onnx`, `.pt`, and raw corpora are excluded from Git via `.gitignore` and distributed as GitHub Release assets. The table above lists the unchanged `v1.0.0` stable cross-encoder bundles; the `v2.2.0` `u1-lm.bin` and `arm_general_u1_kl` ONNX bundle are in the v2.2.0 section above, and the `v2.1.0-experimental` GRU bundles are in the v2 section.

## Prebuilt Model Bundles

See [models/manifest.json](models/manifest.json) for machine-readable metadata.

| Bundle | Base Model | License | Quantization | Zip Size | Zip SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15-v1.zip` ★ | `BAAI/bge-small-zh-v1.5` | **MIT** | `INT8-full` | `13,557,120` B (12.93 MB) | `d1c8aaa667753229b1d95cb5fdbfb370881b340a7a4193a425485a1d721e822d` |
| `minirbt-h256-v1.zip` ★ | `hfl/minirbt-h256` | **Apache-2.0** | `INT8` (MatMul+Gemm) | `10,140,456` B (9.67 MB) | `a6c1ad6b4cabeea5b68124e164d8935192c346fa03148eafe5b2c39fba78b8ed` |
| `minirbt-h288-v1.zip` | `hfl/minirbt-h288` | **Apache-2.0** | `INT8-full` | `6,816,663` B (6.50 MB) | `409c199c0fc6a9da616bd3dbdfb996f2eed47bf3adf3fc35adf49c6cfcf1a495` |
| `hfl-rbt3-v1.zip` | `hfl/rbt3` | **Apache-2.0** | `INT8-full` | `22,360,832` B (21.32 MB) | `49936d468ac64b8920049c9a2f1252937e3ac652ad09c75eeeec829b8ec020be` |

Inner archive files (`vocab-pruned.txt` is `21,808` B, SHA-256 `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb` for all bundles):

- `bge-small-zh-v15-v1.zip`: `model.onnx` `16,025,051` B, SHA-256 `cbc6fce40b47e9c08600a61024748ed9ff30af88e059b6957760115345290d9c`
- `minirbt-h256-v1.zip`: `model.onnx` `11,251,564` B, SHA-256 `873d257c6468647f6b8976a866a2ae2a09a0af02d3398b766e1f44c550e48036`
- `minirbt-h288-v1.zip`: `model.onnx` `8,111,503` B, SHA-256 `ce7512188992dc8343439ae957432f608483c391a6bdd6551662d4617d0ccc44`
- `hfl-rbt3-v1.zip`: `model.onnx` `26,201,294` B, SHA-256 `c53852f808099ccdd73a4bc3ac92e5e606c2151e5af831f425a0848e7ef66fd5`

## Benchmark Summary

### 900 Real `librime` Top-5 Cases

Composed of `AISHELL-1` (300) + `KdConv+CrossWOZ test` (300) + `KdConv-dev+CrossWOZ-val` (300); theoretical Top-5 ceiling is `894/900`.

- **Baseline Rime**: `704/900` (`78.22%`)
- **Static `LCP1`**: `802/900` (`89.11%`, `+98/-0`)
- **`BAAI/bge-small-zh-v1.5`** (`INT8-full`, `12.93 MB` zip) layered after `LCP1`:
  - `m>=1.0`: `843/900` (`93.67%`, `+45/-4`)
  - `m>=2.0`: `838/900` (`93.11%`, `+37/-1`)
  - `m>=4.0`: `822/900` (`91.33%`, `+20/-0`)
- **`hfl/minirbt-h256`** (`INT8`, `9.67 MB` zip) layered after `LCP1`:
  - `m>=2.0`: `829/900` (`92.11%`, `+30/-3`)
  - `m>=3.0`: `821/900` (`91.22%`, `+20/-1`)

### Snapdragon 855 (`GM1901`, `arm64-v8a`, ORT `1.21.0`, `batch=5, seq=10`)

- **`bge-small-zh-v15`**: cold load `163–167 ms`, `p50` `15.7 ms` (1T) / `9.8 ms` (2T) / `6.4 ms` (4T), 1T CPU `15.5 ms`, RSS `+47.5 MB`
- **`minirbt-h256`**: cold load `192–237 ms`, `p50` `8.6 ms` (1T) / `6.5 ms` (2T) / `5.0 ms` (4T), 1T CPU `8.5 ms`, RSS `+36.0 MB`

Full 36-run raw device measurements are archived in [results/gm1901_bench.jsonl](results/gm1901_bench.jsonl).

### Full Comparison — All Trained Models (FP32 PyTorch Checkpoints)

Recommended release bundles remain **`bge-small-zh-v15` (MIT)** and **`minirbt-h256` (Apache-2.0)**. All `summary.json` files are archived in [results/training/](results/training/).

> **License warning**: `uer/*` repositories do **not** declare an explicit license on Hugging Face and are included here strictly for research/benchmark reference. Do **not** redistribute `uer/*`-derived weights as audited open-source releases. `l2-h128` metrics are reconstructed from training log `task-241.log`.

| Run ID | Base Model | License Status | Params | `train-tune` | Hybrid `m>=1.0` | Hybrid `m>=2.0` | Hybrid `m>=3.0` | Hybrid `m>=4.0` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v15` ★ | `BAAI/bge-small-zh-v1.5` | **MIT** | `23.95M` | `91.33%` | `843/900` (`+46/-5`) | `839/900` (`+38/-1`) | `829/900` (`+28/-1`) | `822/900` (`+20/-0`) |
| `minirbt-h256` ★ | `hfl/minirbt-h256` | **Apache-2.0** | `10.35M` | `88.73%` | `829/900` (`+40/-13`) | `830/900` (`+31/-3`) | `820/900` (`+19/-1`) | `813/900` (`+12/-1`) |
| `minirbt-h288` | `hfl/minirbt-h288` | **Apache-2.0** | `12.31M` | `89.40%` | `828/900` (`+36/-10`) | `825/900` (`+28/-5`) | `821/900` (`+21/-2`) | `816/900` (`+14/-0`) |
| `hfl-rbt3` | `hfl/rbt3` | **Apache-2.0** | `38.48M` | `92.13%` | `840/900` (`+46/-8`) | `839/900` (`+39/-2`) | `835/900` (`+34/-1`) | `823/900` (`+21/-0`) |
| `l4-h512` | `uer/chinese_roberta_L-4_H-512` | Unspecified on HF (ref only) | `23.95M` | `91.47%` | `839/900` (`+45/-8`) | `835/900` (`+38/-5`) | `829/900` (`+29/-2`) | `821/900` (`+21/-2`) |
| `l4-h256` | `uer/chinese_roberta_L-4_H-256` | Unspecified on HF (ref only) | `8.77M` | `89.57%` | `827/900` (`+39/-14`) | `829/900` (`+34/-7`) | `828/900` (`+28/-2`) | `817/900` (`+15/-0`) |
| `l2-h128` | `uer/chinese_roberta_L-2_H-128` | Unspecified on HF (ref only) | `3.18M` | `86.47%` | `819/900` (`+34/-17`) | `816/900` (`+19/-5`) | `812/900` (`+11/-1`) | `805/900` (`+4/-1`) |

### ONNX Export & Quantization (4 Explicitly Licensed Models)

Archived in [results/onnx-export/](results/onnx-export/). All variants use vocab pruning (`21,128 -> 5,483`).

| Model | Variant | Raw Size | Deflated (zlib) | Hybrid `m>=2.0` (vs `LCP1`) |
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

### Offline Teacher Models (`train-tune`, 3,000 Groups)

Archived in [results/teacher-tune/](results/teacher-tune/). Dict-weight Top-1 baseline on `train-tune` is `2359/3000` (`78.63%`).

| Teacher Model (Apache-2.0, offline only) | `alpha=0.0` Top-1 | Report |
| --- | --- | --- |
| `Qwen/Qwen2.5-0.5B-Instruct` | `2667/3000` (`88.90%`) | [qwen05b-period.json](results/teacher-tune/qwen05b-period.json) |
| `Qwen/Qwen2.5-0.5B` | `2672/3000` (`89.07%`) | [qwen05b-base-period.json](results/teacher-tune/qwen05b-base-period.json) |
| `Qwen/Qwen2.5-1.5B` (selected) | `2686/3000` (`89.53%`) | [qwen15b-base-period.json](results/teacher-tune/qwen15b-base-period.json) |

## ONNX Integration Protocol

- **Inputs**: `input_ids` / `attention_mask` / `token_type_ids` (`int64`, shape `[batch, seq]`)
- **Output**: `score` (`float32`, shape `[batch]`)
- **Tokenization**: `[CLS] + trailing(context, 16) + [SEP] + candidate(<=6) + [SEP]` (`token_type_ids`: `0` for first segment including both boundaries, `1` for candidate + trailing `[SEP]`)
- **Special token IDs**: `[PAD]=0`, `[UNK]=1`, `[CLS]=2`, `[SEP]=3`, `[MASK]=4`
- **Reranking rule (use on demand only)**: compare only among same-length candidates (preferably by Unicode code-point length); default threshold `bestScore - top1Score >= 2.0`; keep original order on ties. Do **not** run unconditionally on every keystroke — see [Real-World Findings & On-Demand Guidance](#real-world-findings--on-demand-guidance) below.

## Real-World Findings & On-Demand Guidance

Offline Top-1 gains on curated 900-case homophone benchmarks do **not** automatically translate into better daily typing experience. Based on real daily use and architecture review in `rime-lince-android` (especially when the IME already runs `qwen-zh-hans.gram` with `translator/contextual_suggestions: true`), tiny bidirectional cross-encoder rerankers **must be used strictly on demand**, never as an unconditional global reranker on every keystroke:

1. **Candidate jitter breaks muscle memory**: context-sensitive reordering causes the same pinyin to drift across contexts; knocking a familiar Top-1 word down a slot destroys blind-typing confidence.
2. **Objective mismatch with strong grammar decoding**: under 2–4 character chunked streaming input with `contextual_suggestions`, `librime-octagram` (`qwen-zh-hans.gram`) already captures most local phrasing gains at decode time. Bidirectional semantic models favor topical content words and can demote high-frequency function words and connectives.
3. **Asymmetric user penalty**: overturning a correct Top-1 hurts noticeably more than rescuing an occasional hard homophone helps.
4. **Heterogeneous candidate pools & length bias**: runtime IME candidate lists mix full phrases, partial words, and correction candidates; without strict same-length isolation, shorter fragments can wrongly overtake full phrases.
5. **Async swap & tail-latency hazard**: rendering baseline candidates first and swapping them asynchronously without a hard timeout budget risks last-moment jumps right before a user taps a key.

**Recommended deployment posture (on-demand fallback, not always-on)**:

- **Bypass low-entropy / high-frequency inputs**: skip neural reranking for short 1–2 char words, high-frequency function words, and high-confidence decoder margins.
- **Trigger only in narrow gaps**: reserve inference for low-confidence ties, long-range topic disambiguation beyond the grammar model's n-gram window, or correction branches, strictly inside same-length groups.
- **Hard guardrails & latency budget**: keep a conservative flip margin (`bestScore - top1Score >= 2.0` or higher), enforce a strict timeout that drops late results, and avoid mutating already-rendered candidates asynchronously.
- **Default product recommendation**: when an IME already ships a strong static grammar model (e.g. `qwen-zh-hans.gram`), treat ONNX neural reranking as an optional on-demand capability rather than an always-on default dependency.

> Note: these are qualitative daily-use and engineering findings; the archived 900-case benchmark and GM1901 latency numbers continue to reflect the measured offline/microbenchmark results.

## Reproducing the Pipeline

```bash
pip install -r requirements.txt
python3 -m unittest discover -s scripts -p "test_*.py" -v
```

See the Chinese [README.md](README.md) for the full step-by-step CLI commands, or inspect `scripts/*.py --help`.

## License

- Repository docs and manifests: **Apache-2.0** (see [LICENSE](LICENSE)).
- Migrated scripts under `scripts/` retain `# SPDX-License-Identifier: LGPL-2.1-or-later` headers.
- Prebuilt model bundles retain their upstream licenses (**MIT** for `bge-small-zh-v15`, **Apache-2.0** for `minirbt-h256`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
