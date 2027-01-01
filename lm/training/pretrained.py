# SPDX-License-Identifier: Apache-2.0
"""Score released historical GRU bundles using the same native frontier runner.

This stdlib-only adapter encodes text and validates the bundle. It intentionally
uses the native runner, rather than substituting sequential batch1 inference:
dynamic activation quantization depends on the ordered frontier batch.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(bundle):
    bundle = bundle.resolve(strict=True)
    manifest = json.loads((bundle / "manifest.json").read_text())
    required = {"config.json", "vocab-pruned.txt", "step-int8.onnx",
                *["graphs/" + name + ".onnx" for name in
                  ("core-projected", "input-projection", "frontier-quant", "batched-head-softmax")]}
    if not required.issubset(manifest["files"]):
        raise ValueError("incomplete model bundle")
    for name, spec in manifest["files"].items():
        path = (bundle / name).resolve(strict=True)
        if not path.is_relative_to(bundle):
            raise ValueError("manifest path escapes bundle")
        if path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
            raise ValueError("bundle checksum mismatch: " + name)
    config = json.loads((bundle / "config.json").read_text())
    if config["format"] != "lince-ime-models.gru-int8.v1" or config["width"] not in (192, 256, 320):
        raise ValueError("unsupported model config")
    values = (bundle / "vocab-pruned.txt").read_text(encoding="utf-8").splitlines()
    if len(values) != config["vocab_size"] or len(set(values)) != len(values):
        raise ValueError("invalid character map")
    if values[:3] != ["[PAD]", "[UNK]", "[CLS]"]:
        raise ValueError("historical map requires PAD=0, UNK=1, BOS/CLS=2")
    return config, {text: i for i, text in enumerate(values)}


def score(bundle, binary, runtime, context, candidates, output, threads=2):
    config, vocab = validate(bundle)
    if not candidates or any(not isinstance(x, str) or not x for x in candidates):
        raise ValueError("nonempty candidates required")
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((runtime / "runtime.json").read_text())
    if sha(runtime / metadata["soname"]) != metadata["library_sha256"]:
        raise ValueError("private runtime changed; rerun the runtime helper in a new directory")
    output.mkdir(parents=True)
    row = {"id": "request-0", "context_ids": [vocab.get(c, 1) for c in context],
           "candidate_ids": [[vocab.get(c, 1) for c in text] for text in candidates]}
    frozen, scores = output / "input.jsonl", output / "scores.jsonl"
    frozen.write_text(json.dumps(row) + "\n")
    command = [str(binary.resolve(strict=True)), "--mode", "projected", "--graphs", str((bundle / "graphs").resolve()),
               "--threads", str(threads), "--input", str(frozen.resolve()), "--scores", str(scores.resolve()),
               "--seconds", "0", "--warmup", "0", "--cache", "0"]
    result = subprocess.run(command, capture_output=True, text=True,
                            env=dict(os.environ, LD_LIBRARY_PATH=str(runtime.resolve())))
    (output / "native.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"native scorer failed ({result.returncode}); retain {output} and stop")
    actual = [json.loads(line) for line in scores.read_text().splitlines()]
    if len(actual) != 1 or actual[0]["id"] != row["id"] or len(actual[0]["scores"]) != len(candidates):
        raise ValueError("native output IDs/counts differ")
    values = actual[0]["scores"]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite native score")
    report = {"model": config["model_id"], "candidates": candidates, "scores": values,
              "order": sorted(range(len(values)), key=lambda i: (-values[i], i)),
              "scope": "native full-frontier INT8 scoring; no cross-request cache; not end-to-end IME latency"}
    (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "binary", "runtime", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--context", default="")
    p.add_argument("--candidates", nargs="+", required=True)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    print(json.dumps(score(args.bundle, args.binary, args.runtime, args.context,
                           args.candidates, args.output, args.threads), ensure_ascii=False))


if __name__ == "__main__":
    main()
