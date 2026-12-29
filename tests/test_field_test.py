"""Synthetic enrollment pilot tests. No saved recordings or network access."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.field_test import evaluate, read_manifest
from src.matcher import Clip


def sample():
    def make(i, j):
        states = np.eye(10)[[i, i]]
        states[0, (i+1) % 10] = (j+1)*0.03
        ident = f"t{i}-{j}"
        return Clip.from_hidden(ident, "hash-"+ident, states)
    return [[make(i, j) for j in range(3)] for i in range(10)]


class FieldTest(unittest.TestCase):
    def test_clean_aggregate(self):
        report = evaluate(sample())
        self.assertFalse(report["auto_speak"])
        self.assertEqual(report["attempts"], 30)
        self.assertEqual(report["one_reference"], report["two_references"])
        self.assertNotIn("hash-", json.dumps(report))
        self.assertNotIn("t0-0", json.dumps(report))
        for arm in ("one_reference", "two_references"):
            result = report[arm]
            self.assertEqual(result["queries"], 10)
            self.assertEqual(result["top1"], 10)
            self.assertEqual(result["top3_rate"], 1.)

    def test_separate_ranks_fixed_query(self):
        rows = sample()
        # Query 1 is closer to phrase 2 than 1. Its own first take is still runner-up.
        rows[0][2] = Clip.from_hidden("other", "q", [[.8, 1.] + [0.]*8])
        # Second reference of phrase 2 resembles a different phrase.
        rows[1][1] = Clip.from_hidden("off", "off-ref", [[0., 0., 1.] + [0.]*7])
        result = evaluate(rows)
        self.assertEqual(result["one_reference"]["top1"], 9)
        self.assertEqual(result["one_reference"]["top3"], 10)
        self.assertEqual(result["two_references"]["top1"], 10)

    def test_failed_and_invalid_inputs(self):
        rows = sample()
        rows[3][2] = None
        rows[4][1] = None
        result = evaluate(rows)
        self.assertEqual(result["one_reference"]["failures"], 1)
        self.assertEqual(result["one_reference"]["top1_rate"], .9)
        self.assertEqual(result["two_references"]["failures"], 10)
        self.assertFalse(result["two_references"]["bank_ready"])
        self.assertEqual(result["two_references"]["top3_rate"], 0.)
        self.assertRaises(ValueError, evaluate, rows[:-1])
        self.assertRaises(ValueError, evaluate, [row[:2] for row in rows])

    def test_source_or_fingerprint_or_states_overlap(self):
        rows = sample()
        a, b = rows[0][0], rows[-1][-1]
        for duplicate in (Clip(a.source, b.fingerprint, b.mean, b.frames),
                          Clip(b.source, a.fingerprint, b.mean, b.frames),
                          Clip(b.source, b.fingerprint, a.mean.copy(), a.frames.copy())):
            rows[-1][-1] = duplicate
            self.assertRaises(ValueError, evaluate, rows)

    def test_manifest_denies_escape_and_duplicates(self):
        rows = [[None]*3 for _ in range(10)]
        for name in ("../outside.npz", "/absolute.npz", "fake.csv", "duplicate.npz"):
            item = {"source":"source-1", "file":name}
            rows[0] = [item, None, item]
            with patch.object(Path, "read_text", return_value=json.dumps(rows)), \
                 patch("src.field_test._load_clip", return_value=None):
                self.assertRaises(ValueError, read_manifest, Path("pilot.json"))

    def test_npz_path_uses_hidden_only_no_pickle(self):
        rows = [[{"source":str(i*3+j), "file":f"{i*3+j}.npz"} for j in range(3)] for i in range(10)]
        load = np.load
        def simulate(path, *, allow_pickle):
            self.assertFalse(allow_pickle)
            i, j = divmod(int(path.stem), 3)
            states = np.eye(10)[[i, i]]
            states[0, (i+1) % 10] = (j+1)*.03
            data = io.BytesIO()
            np.savez(data, hidden=states)
            data.seek(0)
            return load(data, allow_pickle=False)
        with patch.object(Path, "read_text", return_value=json.dumps(rows)), \
             patch("src.field_test.np.load", side_effect=simulate):
            result = evaluate(read_manifest("pilot.json"))
        self.assertEqual(result["one_reference"]["top1"], 10)
        self.assertEqual(result["two_references"]["top1"], 10)

    def test_manifest_keeps_missing_and_corrupt_inputs(self):
        rows = [[{"source":str(i*3+j), "file":f"{i*3+j}.npz"} for j in range(3)] for i in range(10)]
        with patch.object(Path, "read_text", return_value=json.dumps(rows)), \
             patch("src.field_test.np.load", side_effect=[FileNotFoundError(), ValueError()]*15):
            result = evaluate(read_manifest("pilot.json"))
        self.assertEqual(result["missing_queries"], 10)
        self.assertEqual(result["two_references"]["missing_references"], 20)
        self.assertEqual(result["one_reference"]["failures"], 10)


if __name__ == "__main__":
    unittest.main()
