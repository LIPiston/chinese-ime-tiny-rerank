# SPDX-License-Identifier: Apache-2.0
"""Leakage and interchange-format regression checks; no external data."""
import unittest

from .data import deduplicate, grams, normalise, pieces, split_rows


class DataTests(unittest.TestCase):
    def test_require_group_and_complete_candidates(self):
        with self.assertRaises(ValueError):
            normalise({"target": "例"}, 0)
        with self.assertRaises(ValueError):
            normalise({"target": "例", "group_id": "g", "candidates": ["另"]}, 0)

    def test_connected_speakers_dialogues(self):
        rows = [normalise({"id": str(i), "target": f"文本{i}", "group_id": f"g{i}",
                           "speaker": f"s{i}", "dialogue_id": f"d{i}"}, i) for i in range(100)]
        rows[1]["speaker"] = rows[0]["speaker"]
        rows[2]["dialogue_id"] = rows[1]["dialogue_id"]
        for seed in ("a", "b", "c"):
            splits = split_rows(rows, 20, 20, seed)
            where = {r["id"]: name for name, values in splits.items() for r in values}
            self.assertEqual(where["0"], where["1"])
            self.assertEqual(where["1"], where["2"])

    def test_exact_and_shared8_removed(self):
        def row(i, text, context=""):
            return normalise({"id": i, "group_id": i, "target": text, "context": context}, 0)
        data = {"test": [row("a", "甲乙丙丁戊己庚辛壬")],
                "tune": [row("b", "独立调优")],
                "train": [row("c", "独立训练"), row("d", "甲乙丙丁戊己庚辛癸"), row("e", "别的", "独立调优")]}
        kept, removed = deduplicate(data)
        self.assertEqual([r["id"] for r in kept["train"]], ["c"])
        self.assertEqual(removed["train"], 2)
        texts = {s: set().union(*(pieces(r) for r in v)) for s, v in kept.items()}
        for a, b in (("train", "tune"), ("train", "test"), ("tune", "test")):
            self.assertFalse(texts[a] & texts[b])
            self.assertFalse(grams(texts[a]) & grams(texts[b]))


if __name__ == "__main__":
    unittest.main()
