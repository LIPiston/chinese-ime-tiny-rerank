#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Portable corpus conversion, group splitting, and character vocabulary tools.

The converter deliberately accepts a small, documented interchange format instead
of discovering files in a developer's home directory.  A record is a JSON object
with ``context`` and ``target`` strings, a stable ``group_id``, and optional
``speaker``/``dialogue_id`` fields.  ``candidates`` may be supplied for evaluation.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping


SPECIAL = ["<pad>", "<unk>", "<bos>"]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def open_text(path: Path, mode: str = "rt"):
    return gzip.open(path, mode, encoding="utf-8") if path.suffix == ".gz" else path.open(mode, encoding="utf-8")


def read_json_records(path: Path) -> list[dict]:
    """Read JSONL/JSONL.GZ or a JSON array without recursive path discovery."""
    with open_text(path) as f:
        text = f.read()
    if path.suffix == ".json" or path.name.endswith(".json.gz"):
        obj = json.loads(text)
        if not isinstance(obj, list):
            raise ValueError(f"{path}: expected a JSON array")
        return [dict(x) for x in obj]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def normalise(raw: Mapping, index: int) -> dict:
    """Convert one user's record into the canonical flat format."""
    context = raw.get("context", raw.get("prefix", ""))
    target = raw.get("target", raw.get("text", ""))
    if not isinstance(context, str) or not isinstance(target, str) or not target:
        raise ValueError(f"record {index}: target/text is empty")
    speaker = str(raw.get("speaker", raw.get("speaker_id", "")))
    dialogue = str(raw.get("dialogue_id", raw.get("dialogue", raw.get("conversation_id", ""))))
    group = str(raw.get("group_id", raw.get("group", "")))
    if not group:
        raise ValueError(f"record {index}: a stable group_id is required; row numbers are not independent groups")
    candidates = raw.get("candidates")
    if candidates is None:
        candidates = [target]
    if not isinstance(candidates, list) or any(not isinstance(x, str) or not x for x in candidates):
        raise ValueError(f"record {index}: candidates must be a list of nonempty strings")
    if target not in candidates:
        raise ValueError(f"record {index}: target must occur in the supplied candidate set; no gold injection")
    return {
        "id": str(raw.get("id", digest(f"{group}|{context}|{target}")[:24])),
        "group_id": group,
        "namespace": str(raw.get("namespace", "corpus")),
        "speaker": speaker,
        "dialogue_id": dialogue,
        "context": context,
        "target": target,
        "candidates": list(dict.fromkeys(candidates)),
    }


def split_rows(rows: list[dict], test_percent: int, tune_percent: int, seed: str) -> dict[str, list[dict]]:
    if test_percent < 0 or tune_percent < 0 or test_percent + tune_percent >= 100:
        raise ValueError("test/tune percentages must be non-negative and sum to less than 100")
    out = {"train": [], "tune": [], "test": []}
    # Connected components prevent speakers shared across dialogues (and the
    # converse) from crossing partitions. IDs are local to an explicit corpus
    # namespace, not to an individual row or file.
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    row_keys = []
    for i, row in enumerate(rows):
        keys = [(row["namespace"], field, row[field]) for field in ("group_id", "speaker", "dialogue_id") if row[field]]
        row_keys.append(keys)
        for key in keys:
            if key in owner:
                parent[root(i)] = root(owner[key])
            owner[key] = i
    component_keys = {}
    for i, keys in enumerate(row_keys):
        component_keys.setdefault(root(i), []).extend(keys)
    names = {k: json.dumps(sorted(set(v)), ensure_ascii=False) for k, v in component_keys.items()}
    for i, row in enumerate(rows):
        bucket = int(digest(f"{seed}:{names[root(i)]}")[:8], 16) % 100
        split = "test" if bucket < test_percent else "tune" if bucket < test_percent + tune_percent else "train"
        out[split].append(row)
    for rows_for_split in out.values():
        rows_for_split.sort(key=lambda r: r["id"])
    if not out["train"] or not out["tune"] or not out["test"]:
        raise ValueError("split produced an empty partition; add records or adjust percentages")
    return out


def pieces(row: Mapping) -> set[str]:
    return {x for x in [row["context"], row["target"], *row["candidates"]] if x}


def grams(texts: Iterable[str]) -> set[str]:
    return {s[i:i + 8] for s in texts for i in range(len(s) - 7)}


def deduplicate(splits: dict[str, list[dict]]) -> tuple[dict, dict]:
    """Holdout priority: reject cross-split exact text and all shared 8-grams."""
    reserved, reserved8, seen = set(), set(), set()
    kept, removed = {}, {}
    for name in ("test", "tune", "train"):
        kept[name] = []
        for row in splits[name]:
            key = (row["context"], row["target"], tuple(row["candidates"]))
            texts = pieces(row)
            if key in seen or texts & reserved or grams(texts) & reserved8:
                continue
            seen.add(key)
            kept[name].append(row)
        all_text = set().union(*(pieces(r) for r in kept[name]))
        reserved.update(all_text)
        reserved8.update(grams(all_text))
        removed[name] = len(splits[name]) - len(kept[name])
    if any(not values for values in kept.values()):
        raise ValueError("deduplication emptied a split; provide more independent data (do not move training rows into test)")
    return kept, removed


def make_vocab(rows: Iterable[Mapping], existing: Path | None = None) -> list[str]:
    if existing:
        vocab = [x.rstrip("\n") for x in existing.read_text(encoding="utf-8").splitlines() if x.strip()]
        if vocab[: len(SPECIAL)] != SPECIAL:
            raise ValueError(f"{existing}: first vocabulary entries must be {SPECIAL}")
        if len(vocab) != len(set(vocab)):
            raise ValueError(f"{existing}: duplicate vocabulary entry")
        return vocab
    chars = set()
    for row in rows:
        chars.update(str(row.get("context", "")))
        chars.update(str(row.get("target", "")))
        chars.update("".join(map(str, row.get("candidates", []))))
    return SPECIAL + sorted(chars)


def prepare(args: argparse.Namespace) -> None:
    source = Path(args.input)
    out = Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.allow_existing:
        raise FileExistsError(f"refusing to overwrite non-empty output: {out}")
    raw = read_json_records(source)
    rows = [normalise(r, i) for i, r in enumerate(raw)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate record IDs; provide distinct stable IDs")
    splits, removed = deduplicate(split_rows(rows, args.test_percent, args.tune_percent, args.seed))
    # Derive a vocabulary from train only.  Supplying a pre-audited vocabulary is
    # explicit and intentional; otherwise test text cannot influence the model.
    vocab = make_vocab(splits["train"], Path(args.vocab) if args.vocab else None)
    out.mkdir(parents=True, exist_ok=True)
    for name, values in splits.items():
        write_jsonl(out / f"{name}.jsonl", values)
    (out / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    manifest = {
        "format": "lince-ime-models.char-gru.v1",
        "source": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "split_seed": args.seed,
        "split_rule": "connected namespace/group/speaker/dialogue components; sha256(seed:sorted_component_keys)[:8] mod 100",
        "dedup_rule": "test then tune then train; reject cross-split exact context/target/candidate and shared 8-character substring; dedup identical rows",
        "removed": removed,
        "counts": {k: len(v) for k, v in splits.items()},
        "vocab_size": len(vocab),
        "vocab_sha256": hashlib.sha256((out / "vocab.txt").read_bytes()).hexdigest(),
        "files": {f"{s}.jsonl": hashlib.sha256((out / f"{s}.jsonl").read_bytes()).hexdigest() for s in splits},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


def build_parser(subparsers) -> None:
    p = subparsers.add_parser("prepare", help="convert flat JSON records, split groups, and write a character vocabulary")
    p.add_argument("--input", required=True, help="JSONL, JSONL.GZ, or JSON array")
    p.add_argument("--output", required=True)
    p.add_argument("--vocab", help="optional existing vocabulary; otherwise derive from supplied records")
    p.add_argument("--test-percent", type=int, default=10)
    p.add_argument("--tune-percent", type=int, default=10)
    p.add_argument("--seed", default="lince-ime-v1")
    p.add_argument("--allow-existing", action="store_true")
    p.set_defaults(func=prepare)
