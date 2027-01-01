# SPDX-License-Identifier: Apache-2.0
"""Validate a local Linux ORT library, prepare a private soname, run a tool.

No download, system installation, shared-directory writes, or global environment
changes. Supply an already installed library, the actual build headers, and the
expected runtime version. ELF and ORT API compatibility are checked before use.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def elf(path: Path):
    header = subprocess.check_output(["readelf", "-h", str(path)], text=True, env=dict(os.environ, LC_ALL="C"))
    dynamic = subprocess.check_output(["readelf", "-d", str(path)], text=True, env=dict(os.environ, LC_ALL="C"))
    fields = {key: re.search(rf"^\s*{key}:\s*(.*)$", header, re.M).group(1) for key in ("Class", "Machine")}
    fields["needed"] = re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic)
    soname = re.search(r"\(SONAME\).*?\[(.*?)\]", dynamic)
    fields["soname"] = soname.group(1) if soname else None
    return fields


def prepare(library: Path, headers: Path, binary: Path, output: Path, expected_version: str):
    library, headers, binary = library.resolve(strict=True), headers.resolve(strict=True), binary.resolve(strict=True)
    output = output.absolute()
    root = Path.cwd().resolve()
    if not output.resolve().is_relative_to(root):
        raise ValueError("runtime directory must be inside the current workspace")
    if (root / ".git").exists():
        ignored = subprocess.run(["git", "check-ignore", "--quiet", str(output / "runtime.json")], cwd=root)
        if ignored.returncode != 0:
            raise ValueError("choose a Git-ignored runtime directory, e.g. lm/build/ort-private")
    if output.exists():
        raise FileExistsError("refusing to replace an existing runtime directory")
    actual, required = elf(library), elf(binary)
    if (actual["Class"], actual["Machine"]) != (required["Class"], required["Machine"]):
        raise ValueError("ELF library and executable architectures differ")
    if actual["soname"] != "libonnxruntime.so.1" or actual["soname"] not in required["needed"]:
        raise ValueError("library SONAME does not match the executable DT_NEEDED")
    header_text = (headers / "onnxruntime_c_api.h").read_text()
    api = int(re.search(r"^#define ORT_API_VERSION\s+(\d+)", header_text, re.M).group(1))

    class ApiBase(ctypes.Structure):
        _fields_ = [("get_api", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint32)),
                    ("version", ctypes.CFUNCTYPE(ctypes.c_char_p))]

    loaded = ctypes.CDLL(str(library))
    loaded.OrtGetApiBase.restype = ctypes.POINTER(ApiBase)
    base = loaded.OrtGetApiBase().contents
    version = base.version().decode("ascii")
    if version != expected_version:
        raise ValueError(f"runtime version {version} != explicit expected version {expected_version}")
    if not base.get_api(api):
        raise ValueError(f"runtime {version} does not provide build header API {api}")
    output.mkdir(parents=True)
    (output / actual["soname"]).symlink_to(library)
    report = {"version": version, "header_api": api, "requested_api_supported": True,
              "elf_class": actual["Class"], "machine": actual["Machine"], "soname": actual["soname"],
              "binary_needed": required["needed"], "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
              "library_path": str(library), "header_path": str(headers), "binary_path": str(binary),
              "scope": "private symlink; subprocess-local LD_LIBRARY_PATH; no shared installation changes"}
    (output / "runtime.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--headers", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-version", required=True)
    p.add_argument("--run", nargs=argparse.REMAINDER, help="arguments for the checked binary")
    args = p.parse_args()
    result = prepare(args.library, args.headers, args.binary, args.output, args.expected_version)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_path")}), flush=True)
    if args.run is not None:
        env = dict(os.environ, LD_LIBRARY_PATH=str(args.output.resolve()))
        raise SystemExit(subprocess.run([str(args.binary.resolve()), *args.run], env=env).returncode)


if __name__ == "__main__":
    main()
