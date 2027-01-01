# SPDX-License-Identifier: LGPL-2.1-or-later
"""Compare native original INT8 and same-weight optimized frontier scoring."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from .data import read_json_records


def check(binary: Path, model: Path, graphs: Path, frozen: Path, output: Path, runtime: Path):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    metadata = json.loads((runtime / "runtime.json").read_text())
    library = runtime / metadata["soname"]
    if hashlib.sha256(library.read_bytes()).hexdigest() != metadata["library_sha256"]:
        raise ValueError("private runtime library changed")
    rows = read_json_records(frozen)
    if not rows:
        raise ValueError("empty native inputs")
    env = dict(os.environ, LD_LIBRARY_PATH=str(runtime.resolve()))
    all_scores = []
    for mode, cache in (("baseline", 0), ("projected", 0), ("projected", 1)):
        scores = output / f"{mode}-cache{cache}.jsonl"
        command = [str(binary.resolve()), "--mode", mode, "--threads", "2", "--model", str(model.resolve()),
                   "--graphs", str(graphs.resolve()), "--input", str(frozen.resolve()), "--scores", str(scores.resolve()),
                   "--seconds", "0", "--warmup", "0", "--cache", str(cache)]
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        (output / f"{mode}-cache{cache}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"native run failed {result.returncode}; see {output}")
        all_scores.append(read_json_records(scores))
    checks = []
    order = lambda values: sorted(range(len(values)), key=lambda i: (-values[i], i))
    for values in all_scores[1:]:
        if not len(rows) == len(values) == len(all_scores[0]):
            raise AssertionError("event counts differ")
        differences, identical = [], True
        for row, reference, actual in zip(rows, all_scores[0], values):
            if not row["id"] == reference["id"] == actual["id"]:
                raise AssertionError("event order differs")
            if not len(row["candidate_ids"]) == len(reference["scores"]) == len(actual["scores"]):
                raise AssertionError("candidate counts differ")
            differences.extend(abs(a-b) for a,b in zip(reference["scores"], actual["scores"]))
            identical &= order(reference["scores"]) == order(actual["scores"])
        finite = bool(differences) and all(math.isfinite(x) for x in differences)
        maximum = max(differences) if differences else None
        checks.append({"max_abs_score_diff": maximum, "full_order_identical": identical,
                       "passed": bool(finite and maximum < 1e-5 and identical)})
    report = {"groups": len(rows), "candidates": sum(len(r["candidate_ids"]) for r in rows),
              "input_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
              "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
              "runtime_version": metadata["version"], "header_api": metadata["header_api"],
              "checks_cache0_cache1": checks, "passed": all(c["passed"] for c in checks),
              "scope": "same-platform full frontier scoring; no timing claims; cache only holds recurrent states"}
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise AssertionError("native score/ranking gate failed; retain results and stop")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "graphs", "input", "output", "runtime"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.binary, args.model, args.graphs, args.input, args.output, args.runtime)))
