# SPDX-License-Identifier: Apache-2.0
"""Build a curated source-only ZIP from an explicit Git commit; no model assets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", default="HEAD")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = subprocess.check_output(["git", "rev-parse", "--verify", args.ref + "^{commit}"], text=True).strip()
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit], text=True).splitlines()
    fixed = {"LICENSE", "lm/README.md", "lm/NOTICE.md", "lm/DISTRIBUTION_AUDIT.md",
             "lm/TRAINING_GUIDE.md", "lm/TRAINING_GUIDE_en.md", "lm/PRETRAINED_GUIDE.md",
             "lm/PRETRAINED_GUIDE_en.md", "lm/MODEL_BUNDLE_NOTICE.md"}
    files = {}
    for name in names:
        if name in fixed or name.startswith(("LICENSES/", "lm/training/", "lm/reports/")):
            if not name.endswith((".py", ".txt", ".md", ".json", ".jsonl", "CMakeLists.txt", ".cpp")) and name != "LICENSE":
                raise ValueError("unexpected source asset: " + name)
            if name.endswith(".jsonl") and name != "lm/training/sample/tiny.jsonl":
                raise ValueError("only the original sample may be packaged")
            files[name] = subprocess.check_output(["git", "show", f"{commit}:{name}"])
    files["README.md"] = f"""# lince-ime-models: experimental source tools

This is a **source-tool archive, not a pretrained-model bundle**. It includes
portable GRU192/256/320 training, ONNX export, minimal inference and independent
Debug native tools. No historical corpus, vocabulary, weights, Qwen, raw logs,
runtime libraries or third-party headers are included.

这是源码工具包，不是预训练模型包。使用自己获准的数据；原创24行样例仅演示流程。
该模型给输入法已有候选打分，不是聊天模型、Rime .gram 或 APK。保留既有 .gram。

```sh
python3 -m venv .venv
.venv/bin/pip install -r lm/training/requirements.txt
.venv/bin/python -m lm.training.smoke --output runs/cpu-smoke
```

- [中文指南](lm/TRAINING_GUIDE.md) / [English guide](lm/TRAINING_GUIDE_en.md)
- [License boundaries](lm/NOTICE.md) / [Weight-distribution audit](lm/DISTRIBUTION_AUDIT.md)
- [Source validation](lm/reports/SOURCE_VALIDATION_2027-01-01.md)
- [Phone experiment and limitations](lm/reports/GRU_V2_REPORT_2027-01-01.md)
- Repository and historical documentation: https://github.com/LIPiston/lince-ime-models/tree/{commit}

Source commit: `{commit}`. Apache-2.0 additions and LGPL-2.1-or-later adaptations
retain their file SPDX headers and complete license texts. Dependency installation
is separate. Pretrained GRU weights are separate release assets with their own notices;
this source-only archive does not contain or relicense those weights.
""".encode()
    # An audit citation is a repository reference, not a bundled dependency.
    for name, data in list(files.items()):
        if name.endswith(".md"):
            files[name] = data.replace(b"../scripts/export_tiny_reranker_onnx.py", f"https://github.com/LIPiston/lince-ime-models/blob/{commit}/scripts/export_tiny_reranker_onnx.py".encode())
    manifest = {"format": "lince-ime-models.source-tools.v1", "source_commit": commit,
                "kind": "source-only; no pretrained weights",
                "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in sorted(files.items())}}
    files["SOURCE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2027, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    print(json.dumps({"source_commit": commit, "file_count": len(files), "bytes": args.output.stat().st_size,
                      "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
