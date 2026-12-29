# ASL enrollment pilot

Test whether recording each phrase twice helps an individual signer find a familiar phrase. This is a ten-choice retrieval test with ten queries. It cannot establish accuracy for new signers, continuous translation, arbitrary sentences, or phrases outside the bank. One query changes the rate by ten percentage points.

## Before recording

1. Get consent from a fluent ASL user. Choose ten distinct everyday meanings together and agree on one English label per meaning. Assign them numbers 1 through 10. Keep the private mapping off the repository.
2. Fix the encoder, device and setup before collecting data. Record three rounds, changing phrase order within each round. Start a separate recording for every take. Aim for 1–5 seconds per take. Keep a unique anonymous recording ID for each of the 30 takes. Do not reuse, trim or augment an earlier take to fill another slot.
3. Use take 1 as the reference in the first condition. Use takes 1 and 2 in the second. Reserve take 3 for both conditions. Never select takes after seeing the scores. Keep a failed attempt in its original slot.
4. Use the same local encoder on all takes. Supply the final per-frame encoder states with padding removed, shaped `[frames, features]`. This tool takes pre-segmented states. It does not capture video, extract landmarks, train a model, or speak.

## Run in memory

Use Python with NumPy from the project root. The host application supplies an anonymous source ID, a stable fingerprint of the input pose or recording, and the hidden states for each successful take. Supply `None` for a failed recording or encoding. In-memory processing avoids creating extra copies on disk.

```python
from src.matcher import Clip
from src.field_test import evaluate

def run_pilot(ten_rows):
    # Each row holds take 1, take 2 and take 3 in that order.
    rows = [[None if take is None else Clip.from_hidden(*take)
             for take in row] for row in ten_rows]
    return evaluate(rows)
```

Here each successful `take` is a tuple `(recording_id, fingerprint, hidden)`. Keep the raw clips, states, identifiers and fingerprints private.

## Run with existing local files

If you already have local hidden states in NumPy archives, keep them and the manifest outside the repository. Use trusted numeric arrays named `hidden`. The JSON file must contain ten rows in phrase order. Each row consists of three entries in take order. A single row looks like this.

```json
[
  {"source": "r01", "file": "states/01-1.npz"},
  {"source": "r11", "file": "states/01-2.npz"},
  {"source": "r21", "file": "states/01-3.npz"}
]
```

Use `null` for a failed take. Each path must be relative and remain within the manifest directory. Files with absent or unusable states count as failed takes. The loader rejects repeated paths, source IDs or identical usable states. It cannot reliably detect edits, cropped clips, different cuts of a single recording, or deliberately incorrect IDs. The recorder must verify independence.

```sh
python -B -m src.field_test /path/to/private/pilot.json
python -B -m unittest discover -s tests -p 'test_field_test.py' -v
```

The program prints aggregate numbers only. It does not write results to disk, upload data, or trigger speech.

## Read the report

- Compare `one_reference` and `two_references` using the same ten queries. Each candidate’s score is the mean cosine distance to its enrolled takes. A lower value ranks higher. Exact ties follow the fixed phrase order.
- `top1` and `top3` count queries where the intended phrase ranks first or within the first three. The rates divide by all ten queries. Missing queries and empty predictions count as failures.
- A missing required reference makes the full ten-phrase bank unavailable for that condition. The result shows `bank_ready=false`, ten failures and zero successes. Report this as an enrollment failure. Do not remove a phrase, change the denominator, or compare those zeros as evidence of poor matching.
- If both banks are ready, report both sets of counts and the number of failed takes. Describe how the signer experienced the test separately. Keep confirmation and any subsequent choice to speak under the signer's control.
