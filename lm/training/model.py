#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Character GRU model and deterministic scoring helpers."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class CharGRU(nn.Module):
    def __init__(self, vocab_size: int, width: int = 256, layers: int = 3):
        super().__init__()
        if width not in (192, 256, 320):
            raise ValueError("width must be 192, 256, or 320")
        self.embedding = nn.Embedding(vocab_size, width)
        self.gru = nn.GRU(width, width, layers, batch_first=True)
        self.head = nn.Linear(width, vocab_size)
        self.width = width
        self.layers = layers
        self.vocab_size = vocab_size

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(self.embedding(ids))
        return self.head(hidden)


def vocab_map(path: Path) -> dict[str, int]:
    values = [x.rstrip("\n") for x in path.read_text(encoding="utf-8").splitlines()]
    if values[:3] != ["<pad>", "<unk>", "<bos>"]:
        raise ValueError("vocab must start with <pad>, <unk>, <bos>")
    return {token: index for index, token in enumerate(values)}


def ids(text: str, vocab: Mapping[str, int]) -> list[int]:
    unk = vocab["<unk>"]
    return [vocab.get(char, unk) for char in text]


def sequence_score(model: CharGRU, context: str, candidate: str, vocab: Mapping[str, int], device: torch.device) -> float:
    """Return sum log P(candidate | BOS + context), without EOS or length norm."""
    prefix = [vocab["<bos>"]] + ids(context, vocab)
    target = ids(candidate, vocab)
    if not target:
        return 0.0
    sequence = prefix + target[:-1]
    with torch.inference_mode():
        logits = model(torch.tensor([sequence], dtype=torch.long, device=device))[0]
        logp = F.log_softmax(logits.float(), dim=-1)
        start = len(prefix) - 1
        selected = torch.tensor(target, dtype=torch.long, device=device)
        return float(logp[start : start + len(target)].gather(1, selected[:, None]).sum().cpu())


def score_rows(model: CharGRU, rows: list[dict], vocab: Mapping[str, int], device: torch.device) -> list[dict]:
    result = []
    model.eval()
    for row in rows:
        candidates = row.get("candidates") or [row["target"]]
        values = [sequence_score(model, row.get("context", ""), c, vocab, device) for c in candidates]
        result.append({"id": row["id"], "candidates": list(candidates), "scores": values})
    return result


def ranking(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def topk_metrics(rows: list[dict], scored: list[dict]) -> dict:
    counts = {f"top{k}": 0 for k in (1, 3, 8)}
    for row, values in zip(rows, scored):
        order = ranking(values["scores"])
        gold = values["candidates"].index(row["target"])
        for k in counts:
            counts[k] += int(gold in order[: int(k[3:])])
    n = len(rows)
    return {"n": n, **counts, **{f"{k}_pct": (100.0 * v / n if n else math.nan) for k, v in counts.items()}}
