#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Portable training/evaluation/export CLI for the character-GRU reranker.

Examples are documented in ``TRAINING_GUIDE.md``.  This module has no knowledge
of sibling repositories, local caches, Android paths, or experiment artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import build_parser as build_data_parser, read_json_records, write_jsonl
from .model import CharGRU, Step, ids, ranking, score_rows, topk_metrics, vocab_map


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_vocab(data: Path) -> dict[str, int]:
    for name in ("vocab.txt", "vocab-pruned.txt"):
        if (data / name).is_file():
            return vocab_map(data / name)
    raise FileNotFoundError(f"{data}: expected vocab.txt or vocab-pruned.txt")


def vocab_file(data: Path) -> Path:
    return data / ("vocab.txt" if (data / "vocab.txt").is_file() else "vocab-pruned.txt")


def load_rows(data: Path, split: str) -> list[dict]:
    for suffix in (".jsonl", ".jsonl.gz"):
        path = data / f"{split}{suffix}"
        if path.is_file():
            return read_json_records(path)
    raise FileNotFoundError(f"{data}: missing {split}.jsonl(.gz)")


def make_batch(rows: list[dict], vocab: dict[str, int], device: torch.device, dropout: float, rng: random.Random):
    seqs, starts = [], []
    for row in rows:
        context = row.get("context", "")
        if dropout and rng.random() < dropout:
            context = ""
        context_ids = ids(context, vocab)
        target_ids = ids(row["target"], vocab)
        seq = [vocab["<bos>"]] + context_ids + target_ids
        seqs.append(seq)
        starts.append(len(context_ids))
    width = max(len(x) for x in seqs) - 1
    inp = torch.full((len(seqs), width), vocab["<pad>"], dtype=torch.long, device=device)
    target = torch.full_like(inp, vocab["<pad>"])
    mask = torch.zeros_like(inp, dtype=torch.float32)
    for i, (seq, context_len) in enumerate(zip(seqs, starts)):
        inp[i, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
        target[i, : len(seq) - 1] = torch.tensor(seq[1:], dtype=torch.long, device=device)
        mask[i, context_len : len(seq) - 1] = 1.0
    return inp, target, mask


def checkpoint(path: Path, model: CharGRU, vocab_path: Path, step: int, tune_ce: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "width": model.width, "layers": model.layers,
                "vocab_size": model.vocab_size, "vocab_sha256": sha(vocab_path),
                "dropout": model.dropout, "step": step, "tune_ce": tune_ce}, path)


def load_model(path: Path, vocab: dict[str, int], device: torch.device, vocab_path: Path) -> CharGRU:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    width = int(saved.get("width", 256))
    layers = int(saved.get("layers", 3))
    size = int(saved.get("vocab_size", len(vocab)))
    if size != len(vocab):
        raise ValueError(f"checkpoint vocab size {size} != supplied vocab size {len(vocab)}")
    if saved.get("vocab_sha256") != sha(vocab_path):
        raise ValueError("checkpoint vocabulary SHA256 missing or mismatched; token order must be identical")
    model = CharGRU(size, width, layers, float(saved.get("dropout", .1)))
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def train(args: argparse.Namespace) -> None:
    data = Path(args.data); out = Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.allow_existing:
        raise FileExistsError(f"refusing to overwrite non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    vocab = load_vocab(data); vocab_path = data / ("vocab.txt" if (data / "vocab.txt").is_file() else "vocab-pruned.txt")
    rows = load_rows(data, "train")
    tune = load_rows(data, "tune")
    if args.max_rows:
        rows = rows[: args.max_rows]
    if not rows or not tune:
        raise ValueError("train and tune splits must both be non-empty")
    if args.steps < 1 or args.batch_size < 1 or args.eval_every < 1:
        raise ValueError("steps, batch-size and eval-every must be positive")
    model = CharGRU(len(vocab), args.width, 3, args.gru_dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = random.Random(args.seed)
    best = float("inf"); best_step = 0; started = time.monotonic(); history = []; chars_seen = 0
    for step in range(1, args.steps + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        batch = [rows[rng.randrange(len(rows))] for _ in range(args.batch_size)]
        inp, target, mask = make_batch(batch, vocab, device, args.context_dropout, rng)
        chars_seen += int(mask.sum())
        logits = model(inp)
        loss_each = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1), reduction="none").reshape_as(mask)
        loss = (loss_each * mask).sum() / mask.sum().clamp_min(1)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            model.eval(); total = 0.0; tokens = 0
            with torch.inference_mode():
                for offset in range(0, len(tune), args.batch_size):
                    ti, tt, tm = make_batch(tune[offset : offset + args.batch_size], vocab, device, 0.0, rng)
                    tl = F.cross_entropy(model(ti).reshape(-1, len(vocab)).float(), tt.reshape(-1), reduction="none").reshape_as(tm)
                    total += float((tl * tm).sum()); tokens += int(tm.sum())
            ce = total / max(tokens, 1)
            event = {"step": step, "train_ce": float(loss.detach()), "tune_ce": ce, "seconds": time.monotonic() - started}
            history.append(event); print(json.dumps(event), flush=True)
            if ce < best:
                best, best_step = ce, step
                checkpoint(out / "best.pt", model, vocab_path, step, ce)
    result = {"width": args.width, "layers": 3, "seed": args.seed, "steps": args.steps,
              "best_step": best_step, "best_tune_ce": best, "seconds": time.monotonic() - started,
              "parameters": sum(p.numel() for p in model.parameters()), "vocab_size": len(vocab),
              "target_characters_seen": chars_seen, "gru_dropout": args.gru_dropout,
              "context_dropout": args.context_dropout, "lr": args.lr, "weight_decay": args.weight_decay,
              "batch_size": args.batch_size, "eval_every": args.eval_every,
              "precision": "FP32 (portable example; historical experiments used BF16 forward)",
              "torch": torch.__version__, "vocab_sha256": sha(vocab_path),
              "data_manifest_sha256": sha(data / "manifest.json"),
              "code_sha256": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
              "checkpoint": "best.pt", "checkpoint_sha256": sha(out / "best.pt"), "history": history}
    (out / "training.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    data = Path(args.data); out = Path(args.output)
    if out.exists() and not args.allow_existing:
        raise FileExistsError(f"refusing to overwrite {out}")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device); vocab = load_vocab(data)
    rows = load_rows(data, args.split)
    if not rows: raise ValueError("empty evaluation split")
    model = load_model(Path(args.checkpoint), vocab, device, vocab_file(data))
    scored = score_rows(model, rows, vocab, device)
    out.parent.mkdir(parents=True, exist_ok=True); write_jsonl(out, scored)
    result = {"checkpoint_sha256": sha(Path(args.checkpoint)), "split": args.split,
              "scores_sha256": sha(out), "vocab_sha256": sha(vocab_file(data)),
              "groups": len(rows), "candidates": sum(len(x["scores"]) for x in scored),
              "metrics": topk_metrics(rows, scored)}
    summary = out.with_suffix(out.suffix + ".summary.json")
    summary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


def calibrate(args: argparse.Namespace) -> None:
    score_path = Path(args.scores)
    summary_path = score_path.with_suffix(score_path.suffix + ".summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("split") != "tune" or summary.get("scores_sha256") != sha(score_path):
        raise ValueError("calibration requires unmodified tune scores with a matching evaluation summary")
    if Path(args.output).exists(): raise FileExistsError(args.output)
    if not 0 <= args.quantile <= 1: raise ValueError("quantile must be in [0,1]")
    rows = read_json_records(Path(args.scores))
    if not rows: raise ValueError("empty score file")
    margins = []
    values = []
    for row in rows:
        s = [float(x) for x in row["scores"]]
        if len(s) < 2 or not np.isfinite(s).all(): raise ValueError("scores must be finite and have >=2 candidates")
        order = ranking(s); margins.append(s[order[0]] - s[order[1]]); values.extend(s)
    scale = 1.0 / max(statistics.pstdev(values), 1e-12)
    center = statistics.mean(values)
    threshold = float(np.quantile(np.asarray(margins), args.quantile))
    result = {"fit_split": "tune", "groups": len(rows), "score_center": center, "score_scale": scale,
              "scores_sha256": sha(score_path), "checkpoint_sha256": summary["checkpoint_sha256"],
              "trigger_margin": threshold, "quantile": args.quantile,
              "policy": "fit on tune only; retain original candidate order on ties"}
    result["scope"] = "descriptive neural-score normalization; not the historical gram gate or a fitted correction policy"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


def export(args: argparse.Namespace) -> None:
    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as e:
        raise SystemExit("export requires onnx and onnxruntime; install requirements.txt") from e
    torch.set_num_threads(2)
    data = Path(args.data); out = Path(args.output)
    if out.exists(): raise FileExistsError(f"refusing to overwrite export directory: {out}")
    vocab = load_vocab(data)
    model = load_model(Path(args.checkpoint), vocab, torch.device("cpu"), vocab_file(data))
    out.mkdir(parents=True)
    step = Step(model).eval(); width = model.width
    fp = out / "model-fp32.onnx"; q = out / "model-int8.onnx"
    torch.onnx.export(step, (torch.tensor([2], dtype=torch.long), torch.zeros(3, 1, width)), str(fp),
        input_names=["ids", "state"], output_names=["logp", "next_state"],
        dynamic_axes={"ids": {0: "batch"}, "state": {1: "batch"}, "logp": {0: "batch"}, "next_state": {1: "batch"}},
        opset_version=17, dynamo=False)
    quantize_dynamic(str(fp), str(q), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gemm", "Gather"])
    onnx.checker.check_model(onnx.load(q))
    quantized = onnx.load(q)
    if not any(n.op_type in ("MatMulInteger", "DynamicQuantizeLinear") for n in quantized.graph.node):
        raise ValueError("export contains no actual dynamic integer operators")
    shutil.copyfile(vocab_file(data), out / "vocab.txt")
    result = {"format": "one-token recurrent GRU step", "width": width, "layers": model.layers,
              "checkpoint_sha256": sha(Path(args.checkpoint)), "onnxruntime": ort.__version__,
              "quantization": "ORT dynamic per-channel QInt8 MatMul/Gemm/Gather",
              "vocab_size": len(vocab), "vocab_sha256": sha(out / "vocab.txt"),
              "scoring": "sum natural log P(candidate|BOS+context); no EOS or length normalization; sequential batch1",
              "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in (fp, q, out / "vocab.txt")}}
    (out / "export.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


def verify(args: argparse.Namespace) -> None:
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise SystemExit("verify requires onnxruntime; install requirements.txt") from e
    data = Path(args.data); vocab = load_vocab(data); rows = load_rows(data, args.split)[: args.limit]
    if args.limit < 1 or not rows: raise ValueError("verification needs nonempty rows and a positive limit")
    if Path(args.output).exists(): raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    model = load_model(Path(args.checkpoint), vocab, torch.device("cpu"), vocab_file(data))
    ref = score_rows(model, rows, vocab, torch.device("cpu"))
    opts = ort.SessionOptions(); opts.intra_op_num_threads = args.threads; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(args.onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    vm = vocab; all_scores = []
    for row in rows:
        state = np.zeros((3, 1, model.width), np.float32); last = None
        for token in [vm["<bos>"]] + ids(row.get("context", ""), vm):
            last, state = sess.run(None, {"ids": np.array([token], np.int64), "state": state})
        values = []
        for cand in row["candidates"]:
            local_state = state.copy(); lp = last; value = 0.0
            for char in cand:
                value += float(lp[0, vm.get(char, vm["<unk>"])])
                lp, local_state = sess.run(None, {"ids": np.array([vm.get(char, vm["<unk>"])], np.int64), "state": local_state})
            values.append(value)
        all_scores.append(values)
    diffs = [abs(a - b) for x, y in zip(ref, all_scores) for a, b in zip(x["scores"], y)]
    if not diffs or not np.isfinite(diffs).all(): raise ValueError("empty or nonfinite verification scores")
    same = sum(ranking(x["scores"]) == ranking(y) for x, y in zip(ref, all_scores))
    max_diff = max(diffs, default=0.0); agreement = same / len(rows) if rows else 1.0
    result = {"groups": len(rows), "max_abs_score_diff": max_diff,
              "scope": "sequential batch1 ONNX vs full PyTorch; not dynamic-quantized frontier/trie or phone validation",
              "mean_abs_score_diff": float(np.mean(diffs)) if diffs else 0.0,
              "ranking_agreement": agreement,
              "passed": bool(max_diff <= args.max_abs_diff and agreement >= args.min_ranking),
              "gates": {"max_abs_score_diff": args.max_abs_diff, "min_ranking_agreement": args.min_ranking},
              "checkpoint_sha256": sha(Path(args.checkpoint)), "onnx_sha256": sha(Path(args.onnx))}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    if not result["passed"] and not args.no_fail:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    build_data_parser(sub)
    p = sub.add_parser("train", help="train a 3-layer character GRU")
    p.add_argument("--data", required=True); p.add_argument("--output", required=True); p.add_argument("--width", type=int, choices=[192, 256, 320], default=256)
    p.add_argument("--steps", type=int, default=12000); p.add_argument("--batch-size", type=int, default=64); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--weight-decay", type=float, default=.01); p.add_argument("--context-dropout", type=float, default=.3); p.add_argument("--eval-every", type=int, default=100); p.add_argument("--seed", type=int, default=20270101); p.add_argument("--threads", type=int, default=4); p.add_argument("--device", default="cpu"); p.add_argument("--max-rows", type=int); p.add_argument("--allow-existing", action="store_true"); p.add_argument("--gru-dropout", type=float, default=.1); p.set_defaults(func=train)
    p = sub.add_parser("evaluate", help="score frozen candidates and report top-1/3/8")
    p.add_argument("--data", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--split", choices=["train", "tune", "test"], default="test"); p.add_argument("--output", required=True); p.add_argument("--device", default="cpu"); p.add_argument("--threads", type=int, default=2); p.add_argument("--allow-existing", action="store_true"); p.set_defaults(func=evaluate)
    p = sub.add_parser("calibrate", help="fit score normalization and trigger margin on tune scores")
    p.add_argument("--scores", required=True); p.add_argument("--output", required=True); p.add_argument("--quantile", type=float, default=.25); p.set_defaults(func=calibrate)
    p = sub.add_parser("export", help="export a checkpoint to FP32 and dynamic INT8 ONNX")
    p.add_argument("--data", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--output", required=True); p.set_defaults(func=export)
    p = sub.add_parser("verify", help="compare ONNX scores and rankings with PyTorch")
    p.add_argument("--data", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--onnx", required=True); p.add_argument("--split", choices=["train", "tune", "test"], default="tune"); p.add_argument("--limit", type=int, default=200); p.add_argument("--threads", type=int, default=2); p.add_argument("--max-abs-diff", type=float, default=.25); p.add_argument("--min-ranking", type=float, default=.995); p.add_argument("--no-fail", action="store_true", help="write diagnostic result without non-zero exit on a failed gate"); p.add_argument("--output", required=True); p.set_defaults(func=verify)
    args = parser.parse_args(); args.func(args)


if __name__ == "__main__":
    main()
