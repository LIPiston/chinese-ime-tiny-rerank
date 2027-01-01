# SPDX-License-Identifier: Apache-2.0
"""Package a checked GRU model with an explicitly supplied weight license.

This tool does not determine whether you own or may redistribute its inputs.
Keep that decision separate from corpus, map and tool licensing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "graphs", "vocab", "config", "weights-license", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--source-ref", required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = subprocess.check_output(["git", "rev-parse", "--verify", args.source_ref + "^{commit}"], text=True).strip()
    config = json.loads(args.config.read_text())
    if config["format"] != "lince-ime-models.gru-int8.v1" or not config.get("weight_license"):
        raise ValueError("explicit format and weight_license required")
    files = {"step-int8.onnx": args.model.read_bytes(), "vocab-pruned.txt": args.vocab.read_bytes(),
             "config.json": args.config.read_bytes(), "WEIGHTS_LICENSE.txt": args.weights_license.read_bytes()}
    for name in ("core-projected", "input-projection", "frontier-quant", "batched-head-softmax"):
        files[f"graphs/{name}.onnx"] = (args.graphs / f"{name}.onnx").read_bytes()
    if len(files["vocab-pruned.txt"].decode().splitlines()) != config["vocab_size"]:
        raise ValueError("vocabulary size mismatch")
    for name in ("step-int8.onnx", "vocab-pruned.txt", *[f"graphs/{x}.onnx" for x in
                 ("core-projected", "input-projection", "frontier-quant", "batched-head-softmax")]):
        expected = config["frozen_files"][name]
        if len(files[name]) != expected["bytes"] or hashlib.sha256(files[name]).hexdigest() != expected["sha256"]:
            raise ValueError("input differs from explicit frozen config: " + name)
    source = {"scorer.py": "lm/training/pretrained.py", "runtime.py": "lm/training/runtime.py",
              "native/gru.cpp": "lm/training/native/gru.cpp", "native/CMakeLists.txt": "lm/training/native/CMakeLists.txt",
              "LICENSES/Apache-2.0.txt": "LICENSE", "LICENSES/LGPL-2.1-or-later.txt": "LICENSES/LGPL-2.1-or-later.txt",
              "LICENSES/GPL-2.0-or-later.txt": "LICENSES/GPL-2.0-or-later.txt",
              "NOTICE.md": "lm/MODEL_BUNDLE_NOTICE.md"}
    for name, path in source.items():
        files[name] = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    width = config["width"]
    files["calibration-proxy.json"] = (json.dumps(config["quality_proxy_only"], indent=2) + "\n").encode()
    files["README.md"] = f"""# {config['model_id']}: experimental INT8 model

真实三层字符GRU成品，用于给输入法已有候选做上下文条件评分。不是聊天模型、拼音候选生成器、Rime .gram或APK；保留原.gram。本包包含真实INT8及同权重优化四图、5483字符映射、配置、仅供代理实验的校准、完整许可和Debug原生源码。无语料、聊天记录、Qwen、D标签、运行库或第三方头文件。

Weight license: **{config['weight_license']}**, explicitly selected by the owner for
these self-trained weights; see WEIGHTS_LICENSE.txt. The pruned MiniRBT character
map retains its upstream Apache-2.0 attribution. Native tools retain LGPL-2.1-or-later;
new adapters use Apache-2.0. See NOTICE.md and LICENSES/ for distinct scopes.

## Verify and score / 核验与评分

Linux x86-64 minimal example, Python3.10+ stdlib, CMake3.24+, Ninja, C++17,
readelf, official compatible ONNX Runtime headers/library and nlohmann/json headers.
Dependency paths are explicit; neither system installation nor another checkout
is required. From this extracted root:

```sh
sha256sum -c SHA256SUMS
cmake -S native -B build/debug -G Ninja -DCMAKE_BUILD_TYPE=Debug \\
  -DORT_HEADERS=/path/to/ort/include -DORT_LIBRARY=/path/to/libonnxruntime.so.VERSION \\
  -DJSON_INCLUDE=/path/to/json/include -DVOCAB_SIZE={config['vocab_size']}
cmake --build build/debug --target gru_{width} -j2
python3 runtime.py --library /path/to/libonnxruntime.so.VERSION \\
  --headers /path/to/ort/include --binary build/debug/gru_{width} \\
  --expected-version YOUR_ORT_VERSION --output build/ort-private
python3 scorer.py --bundle . --binary build/debug/gru_{width} --runtime build/ort-private \\
  --context 今天天气 --candidates 很好 好看 好喝 --output runs/example
```

The runtime helper validates architecture, SONAME/DT_NEEDED, actual version and
header API support, then creates a private link with a process-local search path.
`scorer.py` verifies all manifest files, encodes Unicode characters (UNK=1,
BOS/CLS=2), keeps the complete candidate order and invokes the native projected
frontier scorer without cross-request cache. Scores are sums of natural log
probabilities, without EOS or length normalization. Do not substitute sequential
batch1 scoring when checking equivalence: dynamic activation scales depend on
the ordered frontier batch. Native numeric JSONL uses id/context_ids/candidate_ids;
context_ids excludes BOS. `step-int8.onnx` inputs: ids:int64[batch],
state:float32[3,batch,{width}]; outputs: logp and next_state.

These are research artifacts, not a production recommendation. The real INT8
full-ranking gate failed; old-test quality is repeated proxy diagnosis, not a
new blind set. The saved calibration is only the historical gram/dictionary
proxy scale/bias and tau10/flip8 gate, not a production integration policy.
Independent, simulated replay, cold process and end-to-end timings are distinct.
No Android binaries or phone dependency setup are bundled.

中文完整指南 / English guide and exact quality/phone limits:
https://github.com/LIPiston/lince-ime-models/blob/{commit}/lm/PRETRAINED_GUIDE.md
https://github.com/LIPiston/lince-ime-models/blob/{commit}/lm/PRETRAINED_GUIDE_en.md

Training/reproduction source commit: {commit}
https://github.com/LIPiston/lince-ime-models/tree/{commit}/lm/training
""".encode()
    for name, data in files.items():
        if b"/home/" in data:
            raise ValueError("private path in " + name)
    manifest = {"format": "lince-ime-models.model-bundle.v1", "source_commit": commit,
                "model_id": config["model_id"], "weight_license": config["weight_license"],
                "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                          for name, data in sorted(files.items())}}
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2027, 1, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    print(json.dumps({"model_id": config["model_id"], "source_commit": commit,
                      "bytes": args.output.stat().st_size, "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
