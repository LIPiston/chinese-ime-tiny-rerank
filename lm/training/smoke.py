# SPDX-License-Identifier: LGPL-2.1-or-later
"""Low-cost CPU end-to-end check; run from a clean repository root.

Optional --ort-headers/--ort-library/--json-include also build and check the
standalone Debug frontier runner. All generated files stay under --output.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/cpu-smoke"))
    p.add_argument("--ort-headers", type=Path)
    p.add_argument("--ort-library", type=Path)
    p.add_argument("--json-include", type=Path)
    args = p.parse_args()
    root = Path.cwd().resolve()
    if Path(__file__).resolve().parent != root / "lm/training":
        raise RuntimeError("run from the repository root; do not import from another checkout")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    log = args.output / "commands.log"
    env = dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2")

    def run(command, expected=0):
        result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
        with log.open("a") as f:
            f.write(json.dumps(command) + "\n" + result.stdout + result.stderr + "\n")
        if result.returncode != expected:
            raise RuntimeError(f"command failed ({result.returncode}); see {log}")
        return result.stdout

    def cli(*argv):
        return run([sys.executable, "-m", "lm.training.pipeline", *map(str, argv)])

    data = args.output / "data"
    cli("prepare", "--input", "lm/training/sample/tiny.jsonl", "--output", data,
        "--test-percent", 20, "--tune-percent", 20, "--seed", "sample-v2")
    from .data import read_json_records, write_jsonl
    from .pipeline import load_model, load_vocab
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    # Negative tests are expected exceptions, not retried failed jobs.
    checks = {}
    reports = {}
    for width in (192, 256, 320):
        out = args.output / f"gru{width}"
        bundle = args.output / f"onnx{width}"
        cli("train", "--data", data, "--output", out, "--width", width, "--steps", 3,
            "--batch-size", 2, "--eval-every", 2, "--threads", 2, "--seed", 20270101)
        for split in ("tune", "test"):
            cli("evaluate", "--data", data, "--checkpoint", out / "best.pt", "--split", split,
                "--output", out / f"{split}.jsonl")
        cli("calibrate", "--scores", out / "tune.jsonl", "--output", out / "calibration.json")
        run([sys.executable, "-m", "lm.training.pipeline", "calibrate", "--scores", str(out / "test.jsonl"),
             "--output", str(out / "forbidden-test-calibration.json")], expected=1)
        checks[f"{width}_reject_test_calibration"] = not (out / "forbidden-test-calibration.json").exists()
        vocab = load_vocab(data)
        values = (data / "vocab.txt").read_text().splitlines()
        values[3], values[4] = values[4], values[3]
        changed = args.output / f"reordered{width}.txt"
        changed.write_text("\n".join(values) + "\n")
        try:
            load_model(out / "best.pt", vocab, torch.device("cpu"), changed)
        except ValueError as exc:
            if "SHA256" not in str(exc):
                raise
            checks[f"{width}_reject_reordered_vocab"] = True
        else:
            raise AssertionError("accepted reordered vocabulary")
        cli("export", "--data", data, "--checkpoint", out / "best.pt", "--output", bundle)
        cli("verify", "--data", data, "--checkpoint", out / "best.pt", "--onnx", bundle / "model-fp32.onnx",
            "--max-abs-diff", .0001, "--min-ranking", 1, "--output", bundle / "verify-fp32.json")
        cli("verify", "--data", data, "--checkpoint", out / "best.pt", "--onnx", bundle / "model-int8.onnx",
            "--no-fail", "--output", bundle / "verify-int8.json")
        run([sys.executable, "-m", "lm.training.optimize", "--model", str(bundle / "model-int8.onnx"),
             "--output", str(bundle / "graphs"), "--width", str(width)])
        # Unpack a fresh copy, then compare actual scorer output exactly.
        import shutil
        unpacked = args.output / f"unpacked{width}"
        shutil.copytree(bundle, unpacked)
        command = ["--context", "今天天气", "--candidates", "很好", "好看", "好喝"]
        original = run([sys.executable, "-m", "lm.training.infer", "--bundle", str(bundle), *command])
        restored = run([sys.executable, "-m", "lm.training.infer", "--bundle", str(unpacked), *command])
        checks[f"{width}_unpacked_output_identical"] = json.loads(original) == json.loads(restored)
        reports[str(width)] = {"fp32": json.loads((bundle / "verify-fp32.json").read_text()),
                               "int8": json.loads((bundle / "verify-int8.json").read_text())}

    if all((args.ort_headers, args.ort_library, args.json_include)):
        build = args.output / "native"
        run(["cmake", "-S", "lm/training/native", "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Debug",
             f"-DORT_HEADERS={args.ort_headers}", f"-DORT_LIBRARY={args.ort_library}",
             f"-DJSON_INCLUDE={args.json_include}", f"-DVOCAB_SIZE={len(load_vocab(data))}"])
        run(["cmake", "--build", str(build), "-j", "2"])
        from .runtime import prepare
        runtime = args.output / "ort-private"
        prepare(args.ort_library, args.ort_headers, build / "gru_192", runtime, ort.__version__)
        env["LD_LIBRARY_PATH"] = str(runtime.resolve())
        vocab = load_vocab(data)
        rows = read_json_records(data / "tune.jsonl")
        native_rows = [{"id": row["id"], "context_ids": [vocab.get(c, 1) for c in row["context"]],
                        "candidate_ids": [[vocab.get(c, 1) for c in text] for text in row["candidates"]]} for row in rows]
        frozen = args.output / "native-input.jsonl"
        write_jsonl(frozen, native_rows)
        from .native_check import check
        for width in (192, 256, 320):
            bundle = args.output / f"onnx{width}"
            reports[str(width)]["native"] = check(
                build / f"gru_{width}", bundle / "model-int8.onnx", bundle / "graphs",
                frozen, args.output / f"native-check-{width}", runtime)
    if not all(checks.values()):
        raise AssertionError(checks)
    result = {"scope": "original 24-row synthetic CPU smoke; not trained experiment weights or phone speed validation",
              "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
              "clean_import_verified": True, "data": json.loads((data / "manifest.json").read_text()),
              "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "lm/training").rglob("*") if p.is_file() and "__pycache__" not in p.parts},
              "checks": checks, "reports": reports, "workflow_completed": True}
    (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"workflow_completed": True, "checks": checks, "widths": list(reports)}))


if __name__ == "__main__":
    main()
