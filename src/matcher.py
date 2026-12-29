"""Offline, in-memory matching of motion encoder states from independent recordings."""
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

METHODS = ("cosine", "dtw", "duration")


def _unit(x):
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("Missing or invalid encoder signal")
    return x / scale


@dataclass(frozen=True, eq=False)
class Clip:
    source: str
    fingerprint: str
    mean: np.ndarray
    frames: np.ndarray

    @classmethod
    def from_hidden(cls, source, fingerprint, hidden):
        h = np.asarray(hidden, dtype=np.float32)
        if not source or not fingerprint or h.ndim != 2 or not all(h.shape):
            raise ValueError("Need source, pose fingerprint and [frames, features] states")
        return cls(source, fingerprint, _unit(h.mean(axis=0)), _unit(h))


def _dtw(a, b):
    similarities = np.einsum("if,jf->ij", a, b, optimize=False)
    if not np.isfinite(similarities).all():
        raise ValueError("Invalid frame similarity")
    cost = np.clip(1 - similarities, 0, 2)
    prev = np.full(len(b) + 1, np.inf)
    prev[0] = 0
    for row in cost:
        cur = np.full_like(prev, np.inf)
        for j, d in enumerate(row, 1):
            cur[j] = min(cur[j - 1], prev[j], prev[j - 1] + d) + d
        prev = cur
    return prev[-1] / (len(a) + len(b))


def distance(a, b, method="cosine"):
    if method == "cosine":
        return float(np.clip(1 - a.mean @ b.mean, 0, 2))
    if method == "dtw":
        return float(_dtw(a.frames, b.frames))
    if method == "duration":
        return abs(math.log(len(a.frames) / len(b.frames)))
    raise ValueError(f"Unknown method {method!r}")


class Suggestion(NamedTuple):
    text: str
    distance: float


class PhraseBank:
    """Each label maps to one or two separate takes. Results require human selection."""

    def __init__(self, references):
        if not references:
            raise ValueError("Empty phrase bank")
        self._references = {}
        self._sources = set()
        self._fingerprints = set()
        for text, clips in references.items():
            clips = tuple(clips)
            if not text.strip() or len(clips) not in (1, 2):
                raise ValueError("Need a phrase and one or two references")
            if len({c.source for c in clips}) != len(clips):
                raise ValueError("References for a phrase must use separate recordings")
            for clip in clips:
                if clip.fingerprint in self._fingerprints:
                    raise ValueError("Reused reference pose")
                self._sources.add(clip.source)
                self._fingerprints.add(clip.fingerprint)
            self._references[text] = clips

    def suggest(self, query, *, method="cosine"):
        if query.source in self._sources or query.fingerprint in self._fingerprints:
            raise ValueError("Query overlaps a reference recording")
        results = []
        for text, refs in self._references.items():
            d = sum(distance(query, r, method) for r in refs) / len(refs)
            if not math.isfinite(d):
                raise ValueError("Invalid distance")
            results.append(Suggestion(text, d))
        return sorted(results, key=lambda r: (r.distance, r.text))[:3]
