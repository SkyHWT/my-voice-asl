"""Offline, user-confirmed English suggestions for segmented ASL clips."""
from __future__ import annotations

from numbers import Integral
import numpy as np

if __package__:
    from .phrase_ranker import features, score, top_three
else:
    from phrase_ranker import features, score, top_three


def _texts(items):
    if isinstance(items, str):
        raise ValueError("Supply a sequence of phrases")
    items = tuple(items)
    if not items or any(not isinstance(t, str) or not t.strip() for t in items):
        raise ValueError("Each phrase must contain text")
    return tuple(t.strip() for t in items)


class PhraseAssistant:
    """Scores are sums of log probabilities in [clip, intent, wording] order."""

    def __init__(self, phrases, lengths, background, *, threshold,
                 method="mean", weights=None, scorer=None):
        self.phrases = _texts(phrases)
        if len(self.phrases) < 2 or len(set(t.casefold() for t in self.phrases)) != len(self.phrases):
            raise ValueError("Need at least two distinct English phrases")
        self.lengths = np.array(lengths, dtype=float, copy=True)
        if (self.lengths.ndim != 2 or self.lengths.shape[0] != len(self.phrases)
                or self.lengths.shape[1] == 0):
            raise ValueError("Expected [intents, wordings] token lengths")
        self.background = np.array(background, dtype=float, copy=True)
        self.threshold = float(threshold)
        if not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Expected a nonnegative finite threshold")
        if scorer is not None and not callable(scorer):
            raise TypeError("scorer must accept one clip")
        self.scorer, self.method = scorer, method
        self.weights = None if weights is None else np.array(weights, dtype=float, copy=True)
        # Validate dimensions, baseline and calibration before accepting a live query.
        self.suggest_batch(np.zeros((1, *self.lengths.shape)))

    def suggest_batch(self, scores):
        x = features(scores, self.lengths, self.background)
        return [top_three(row, self.phrases, self.threshold)
                for row in score(x, self.method, self.weights)]

    def suggest(self, clip):
        """Use the supplied scorer, or accept one [intents, wordings] matrix."""
        matrix = self.scorer(clip) if self.scorer is not None else clip
        return self.suggest_batch(np.asarray(matrix)[None])[0]


class Draft:
    """Maintain capture order even if the user selects suggestions out of order."""

    auto_speak = False

    def __init__(self):
        self._parts = []
        self._pending = {}

    def offer(self, result):
        choices = _texts(result["choices"])
        if len(choices) > 3:
            raise ValueError("Expected at most three suggestions")
        slot = len(self._parts)
        self._parts.append(None)
        self._pending[slot] = choices
        return slot

    def type_text(self, text):
        """Append a whole typed passage. Internal spaces and newlines are preserved."""
        self._parts.append(_texts([text])[0])

    def _choices(self, slot):
        if type(slot) is not int or slot not in self._pending:
            raise ValueError("Unknown or resolved suggestion")
        return self._pending[slot]

    def choose(self, slot, rank):
        """Only a deliberate 1-based choice commits a signed segment."""
        choices = self._choices(slot)
        if not isinstance(rank, Integral) or isinstance(rank, bool) or not 1 <= rank <= len(choices):
            raise ValueError("Choose a displayed rank starting at 1")
        self._parts[slot] = choices[rank - 1]
        del self._pending[slot]

    def dismiss(self, slot, replacement=None):
        """Reject every suggestion and optionally type a replacement in the same slot."""
        self._choices(slot)
        self._parts[slot] = None if replacement is None else _texts([replacement])[0]
        del self._pending[slot]

    @property
    def preview(self):
        return " ".join(part for part in self._parts if part)

    def confirmed_text(self):
        if self._pending or not self.preview:
            raise ValueError("Resolve all suggestions and supply text first")
        return self.preview


class LocalMoGlossB:
    """CPU adapter for an already loaded, trusted MoGloss B model and tokenizer.

    Accepts a single [frames, 207] preprocessed sequence per call.
    No model loading, network access, pose extraction or file I/O.
    """

    def __init__(self, model, tokenizer, variants, *, batch_size=16):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        groups = tuple(_texts(row) for row in variants)
        if len(groups) < 2 or len(set(map(len, groups))) != 1:
            raise ValueError("Supply equal numbers of wordings for each intent")
        if model.mu.device.type != "cpu" or model.training:
            raise ValueError("Supply a CPU model in eval mode")
        self.model, self.batch_size = model, batch_size
        self.ids = [tokenizer(t).input_ids for group in groups for t in group]
        self.lengths = np.array(list(map(len, self.ids))).reshape(len(groups), -1)
        if (self.lengths <= 0).any():
            raise ValueError("Empty token sequence")

    def __call__(self, frames):
        import torch
        from transformers.modeling_outputs import BaseModelOutput

        m = self.model
        with torch.inference_mode():
            x = torch.as_tensor(frames, device="cpu", dtype=m.mu.dtype)
            if (x.ndim != 2 or x.shape[1] != 207 or not 1 <= len(x) <= m.enc.pos.num_embeddings
                    or not torch.isfinite(x).all() or not x.any()):
                raise ValueError("Expected usable [frames, 207] MoGloss features")
            mask = torch.ones((1, len(x)), dtype=torch.bool)
            motion = m.enc(((x - m.mu) / m.sd)[None], mask)
            h = m.t5.encoder(inputs_embeds=m.proj(motion), attention_mask=mask.long()).last_hidden_state
            result = []
            for start in range(0, len(self.ids), self.batch_size):
                ids = self.ids[start:start + self.batch_size]
                labels = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(row, dtype=torch.long) for row in ids],
                    batch_first=True, padding_value=-100)
                # T5 shifts labels internally. Only non-padding tokens contribute.
                outputs = m.t5(encoder_outputs=BaseModelOutput(last_hidden_state=h.expand(len(ids), -1, -1)),
                               attention_mask=mask.long().expand(len(ids), -1),
                               labels=labels, use_cache=False, return_dict=True)
                loss = torch.nn.functional.cross_entropy(
                    outputs.logits.flatten(0, 1), labels.flatten(), ignore_index=-100,
                    reduction="none").reshape_as(labels)
                result.extend((-loss.sum(1)).tolist())
            values = np.array(result).reshape(self.lengths.shape)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite model scores")
            return values
