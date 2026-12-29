# Use the offline phrase assistant

The assistant ranks a fixed list of English phrases for a segmented ASL clip. It returns up to three suggestions, leaves the selection empty and never plays audio. It does not detect sentence boundaries, decide that a pause means "finished" or translate arbitrary signing. The host app controls clip capture, editing and any explicit read-aloud action.

## Try a mixed draft

Run this from the repository root with Python and NumPy available. All scores and phrases here are invented. They illustrate the interaction and provide no evidence about accuracy.

```python
import numpy as np
from src.assistant_api import Draft, PhraseAssistant

phrases = ["Hello.", "Thank you.", "Please wait.", "Goodbye."]
lengths = np.full((4, 2), 4)
background = np.full((3, 4, 2), -10.0)
assistant = PhraseAssistant(phrases, lengths, background, threshold=1.0)
scores = np.array([[-2, -2], [-8, -8], [-6, -6], [-9, -9]])
opening, closing = assistant.suggest_batch([scores, scores[::-1]])

draft = Draft()
a = draft.offer(opening)
draft.type_text("I left a note. Please read it.")
b = draft.offer(closing)
print(opening["choices"], closing["choices"])
print(draft.preview)  # Only the typed passage is committed so far.

# Simulate two user taps, even if they happen in reverse order.
draft.choose(b, 1)
draft.choose(a, 1)
print(draft.confirmed_text())
# Hello. I left a note. Please read it. Goodbye.
```

Call `offer` in the order the signer contributed the clips. If scoring runs asynchronously, keep capture order in the host app. A tap uses a slot ID and a one-based rank. Use `draft.dismiss(a)` to discard a pending clip or `draft.dismiss(a, "My own words.")` to replace it in place. A resolved slot rejects stale taps. Each typed passage retains its internal spacing and line breaks. The draft joins nonempty passages with a single space.

Show a retry or typing option when `uncertain` is true. A small gap between ranks one and two or an exact tie triggers that warning. The gap is a score difference, not a probability. A phrase outside the bank can still yield a confident suggestion. Let the person review the draft even when the gap is large. `confirmed_text()` refuses to return an empty draft or one with pending slots. It returns a string only.

## Connect a local scorer

For each of the `I` intents, choose one display phrase and `V` equivalent English wordings. Preserve their order for every array. The display phrase can differ from the scored wordings.

| Argument | Shape | Contents |
| --- | --- | --- |
| `phrases` | I | Distinct display strings |
| `lengths` | I × V | Token counts with the same end token used in scoring |
| `background` | B × I × V | Summed log probabilities from B separate calibration clips, B ≥ 2 |
| `suggest_batch(scores)` | N × I × V | Summed log probabilities for N queries |
| `suggest(clip)` | I × V or a clip | Pass one score matrix, or one clip when a scorer is supplied |

A scorer is a callable accepting one clip and returning its I × V matrix. Use identical preprocessing, tokenizer and model for the background and queries. Keep the query recordings out of the calibration set. Handle missing poses or failed scores as a retry or typing opportunity. In evaluation, keep the failures in the denominator.

Set `method` to `mean`, `median`, `normalized` or `calibrated`. The first two summarize background-corrected scores divided by the square root of token count. The third scales by the background standard deviation with a floor. For the fourth, fit a small set of feature weights locally using labeled development clips. The main model stays frozen.

```python
from src.phrase_ranker import features, fit_pairwise

# train_scores has shape [training clips, I, V].
# labels contains one zero-based intent index per training clip.
weights = fit_pairwise(features(train_scores, lengths, background), labels)
assistant = PhraseAssistant(phrases, lengths, background, method="calibrated",
                            weights=weights, threshold=validation_threshold)
```

Choose `threshold` on separate validation recordings for each scoring method and bank size. Include out-of-bank phrases when checking how often incorrect suggestions appear. Freeze the threshold before final testing. The value in the example is illustrative.

## Optional CPU adapter

`LocalMoGlossB` accepts a trusted MoGloss setting B model already loaded in CPU evaluation mode, its tokenizer, and a rectangular list of wordings. It uses PyTorch and Transformers only when called. All model files, the tokenizer and the matching feature extractor must already be available locally. None are bundled or fetched. Observe the noncommercial terms of the research assets.

```python
from src.assistant_api import LocalMoGlossB, PhraseAssistant

# model and tokenizer are supplied by your existing local model loader.
wordings = [
    ["Hello.", "Hi."],
    ["Thank you.", "Thanks."],
    ["Please wait.", "Just a moment, please."],
    ["Goodbye.", "Bye."],
]
scorer = LocalMoGlossB(model, tokenizer, wordings)
background = np.stack([scorer(clip) for clip in calibration_features])
assistant = PhraseAssistant([row[0] for row in wordings], scorer.lengths,
                            background, scorer=scorer, threshold=validation_threshold)
suggestions = assistant.suggest(query_features)
```

Each input is a single preprocessed T × 207 sequence of 69 joints in the model's body, left hand, right hand and face order, before the model's internal mean and standard deviation normalization. Import `prepare_pose` from `src.local_model`. Calling `prepare_pose(xy, scores)` produces this sequence from T × 133 × 2 frame-relative COCO-WholeBody coordinates and T × 133 confidence scores. A raw image, a webcam stream or a different landmark layout needs its own conversion step.

## Run the synthetic checks

```sh
python -B -m unittest discover -s tests -p 'test_api.py' -v
```

## Start from a saved pose

The optional local loader checks the specific checkpoint, T5 configuration, tokenizer JSON and SentencePiece hashes in [local_model.py](src/local_model.py). Provide a trusted directory with those existing resources. The loader has no download path. The examples assume Python 3.11 or later. Inference was checked with PyTorch 2.9.1 and Transformers 4.57.3, using a matching local T5 tokenizer. Keep input files and resources outside the repository.

```python
from src.local_model import load_local, pose_file, translate, hidden_states

model, tokenizer = load_local("/path/to/local/weights")
frames = pose_file("/path/to/private/clip.npz")
draft_text = translate(model, tokenizer, frames)
states = hidden_states(model, frames)  # optional enrollment input
```

A pose NPZ contains numeric arrays named `keypoints` (or `xy`) and `scores`. Use a single signer, one to 1024 frames, coordinates divided by image width and height, confidence zero for missing points. The model expects the same coordinate layout during enrollment, calibration and inference. Treat all poses, transcripts and embeddings as private. The open decoder is experimental.

## Accelerate a fixed bank

With a compatible Apple GPU, move the model **before** building the scorer. Keep model and scorer on the same device. On CPU the ordinary adapter is also available. Packed scoring uses a separate causal mask for each candidate and shares the input encoding. Changes to Transformers attention implementations can affect this path. Check the rankings against the CPU adapter after environment changes.

```python
import torch
from src.packed import PackedMoGlossB

device = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(device)
scorer = PackedMoGlossB(model, tokenizer, wordings)
```

Use this scorer with the same calibration and suggestion calls above. Recompute calibration whenever the bank or preprocessing changes. A calibrated method needs its own weights. Fit them only on separate development clips using `fit_pairwise` in [phrase_ranker.py](src/phrase_ranker.py). The function takes the training feature tensor and the matching correct intent indices. Keep fitted weights and calibration examples local.
