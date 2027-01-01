# SPDX-License-Identifier: Apache-2.0
"""Minimal torch-free sequential batch1 scorer for portable exports."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class Scorer:
    def __init__(self, bundle: Path, variant="int8", threads=2):
        config = json.loads((bundle / "export.json").read_text())
        for name, spec in config["files"].items():
            path = bundle / name
            if path.stat().st_size != spec["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError("bundle integrity check failed: " + name)
        values = (bundle / "vocab.txt").read_text(encoding="utf-8").splitlines()
        if values[:3] != ["<pad>", "<unk>", "<bos>"] or len(set(values)) != len(values):
            raise ValueError("invalid vocabulary")
        self.vocab = {x: i for i, x in enumerate(values)}
        self.width, self.layers = config["width"], config["layers"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(bundle / f"model-{variant}.onnx"), sess_options=options, providers=["CPUExecutionProvider"])

    def step(self, token, state):
        return self.session.run(None, {"ids": np.asarray([token], np.int64), "state": state})

    def score(self, context, candidates):
        vm = self.vocab
        state = np.zeros((self.layers, 1, self.width), np.float32)
        for token in [2] + [vm.get(c, 1) for c in context]:
            last, state = self.step(token, state)
        scores = []
        for text in candidates:
            if not text:
                raise ValueError("empty candidate")
            lp, local = last, state.copy()
            score = 0.0
            for i, char in enumerate(text):
                token = vm.get(char, 1)
                score += float(lp[0, token])
                if i + 1 < len(text):
                    lp, local = self.step(token, local)
            scores.append(score)
        if not candidates or not np.isfinite(scores).all():
            raise ValueError("empty or nonfinite scores")
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--context", default="")
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--variant", choices=["fp32", "int8"], default="int8")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    scores = Scorer(args.bundle, args.variant, args.threads).score(args.context, args.candidates)
    print(json.dumps({"candidates": args.candidates, "scores": scores,
                      "order": sorted(range(len(scores)), key=lambda i: (-scores[i], i)),
                      "scope": "sequential batch1; not frontier/trie benchmark"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
