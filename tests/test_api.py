"""Synthetic inputs only. Run with python -B -m unittest discover -s tests."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assistant_api import Draft, LocalMoGlossB, PhraseAssistant
from src.phrase_ranker import features, fit_pairwise


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.phrases = ["Hello.", "Thank you.", "Just a moment.", "Goodbye."]
        self.lengths = np.full((4, 2), 4)
        self.background = np.full((3, 4, 2), -10.0)
        self.first = np.repeat([[-2.], [-8.], [-6.], [-9.]], 2, axis=1)
        self.last = self.first[::-1].copy()

    def assistant(self, **kwargs):
        kwargs.setdefault("threshold", 1.)
        return PhraseAssistant(self.phrases, self.lengths, self.background, **kwargs)

    def test_batch_and_single(self):
        a = self.assistant()
        batch = a.suggest_batch([self.first, self.last])
        self.assertEqual(batch[0], a.suggest(self.first))
        self.assertEqual(batch[0]["choices"], ["Hello.", "Just a moment.", "Thank you."])
        self.assertIsNone(batch[0]["selected"])
        self.assertFalse(batch[0]["uncertain"])
        self.assertFalse(batch[0]["auto_speak"])
        self.assertAlmostEqual(batch[0]["margin"], 2.)
        self.assertEqual(batch[1]["choices"][0], "Goodbye.")

    def test_threshold_and_ties(self):
        self.assertFalse(self.assistant(threshold=2.).suggest(self.first)["uncertain"])
        self.assertTrue(self.assistant(threshold=2.1).suggest(self.first)["uncertain"])
        self.assertTrue(self.assistant(threshold=0.).suggest(self.background[0])["uncertain"])

    def test_callable_and_methods(self):
        x = np.array([np.roll(self.first, i, axis=0) for i in range(4)])
        weights = fit_pairwise(features(x, self.lengths, self.background), np.arange(4))
        for method in ("mean", "median", "normalized", "calibrated"):
            with self.subTest(method=method):
                a = self.assistant(scorer=x.__getitem__, method=method, weights=weights)
                self.assertEqual(a.suggest(2)["choices"][0], self.phrases[2])

    def test_order_and_pending(self):
        a, draft = self.assistant(), Draft()
        first = draft.offer(a.suggest(self.first))
        draft.type_text("I left a note.\nPlease read it.")
        last = draft.offer(a.suggest(self.last))
        draft.choose(last, 1)
        self.assertEqual(draft.preview, "I left a note.\nPlease read it. Goodbye.")
        self.assertRaises(ValueError, draft.confirmed_text)
        draft.choose(first, 2)
        self.assertEqual(draft.confirmed_text(), "Just a moment. I left a note.\nPlease read it. Goodbye.")
        self.assertFalse(draft.auto_speak)

    def test_mistakes_and_rejection(self):
        result = self.assistant().suggest(self.first)
        d = Draft()
        self.assertRaises(ValueError, d.confirmed_text)
        first = d.offer(result)
        for rank in (-1, 0, True, 4, 1.5):
            self.assertRaises(ValueError, d.choose, first, rank)
        d.dismiss(first)
        self.assertRaises(ValueError, d.choose, first, 1)
        self.assertRaises(ValueError, d.confirmed_text)
        second = d.offer(result)
        d.type_text("Please.")
        d.dismiss(second, "Try again.")
        self.assertEqual(d.confirmed_text(), "Try again. Please.")
        self.assertRaises(ValueError, d.dismiss, second)

    def test_invalid_configuration_and_input(self):
        for bad in (float("nan"), -1, float("inf")):
            self.assertRaises(ValueError, self.assistant, threshold=bad)
        self.assertRaises(ValueError, self.assistant, method="calibrated")
        self.assertRaises(ValueError, self.assistant, method="unknown")
        self.assertRaises(ValueError, self.assistant().suggest, self.first.T)
        self.assertRaises(ValueError, self.assistant().suggest, self.first * np.nan)
        self.assertRaises(ValueError, self.assistant().suggest_batch, self.first)
        self.assertRaises(ValueError, LocalMoGlossB, None, None, [["A"], ["B", "C"]])
        self.background = self.background[:1]
        self.assertRaises(ValueError, self.assistant)


if __name__ == "__main__":
    unittest.main()
