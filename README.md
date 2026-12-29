# My Voice · Short ASL phrases

An offline research module for finding an English phrase from a short, already segmented ASL recording. A person can choose one of three suggestions, type a whole passage, continue signing, and review a single draft. A pause never starts playback. The library has no speech output or network inference.

**[Read the evaluation](reports/RESULTS.md)** · [Methods](METHODS.md) · [Integration](USAGE.md) · [ASL user pilot](FIELD_TEST.md)

## Run the local checks

Use Python 3.11 or newer with NumPy available. The tests use synthetic examples and do not need a model, media, login or network.

```sh
python -B -m unittest discover -s tests -v
```

To try the workflow, run the [mixed-draft example](USAGE.md#try-a-mixed-draft). To score recorded signing you need your own compatible local MoGloss B assets, PyTorch and Transformers. The optional loader accepts normalized COCO-WholeBody poses. It verifies the checkpoint before use. No data, reference captions, model weights or tokens are distributed.

## What is included

- [Draft and suggestions](src/assistant_api.py) preserve the order of signed and typed contributions even when selections arrive out of order. The user resolves every pending suggestion before getting a confirmed draft.
- [Local model](src/local_model.py) prepares poses and supports unprompted English generation or enrollment. [Packed scoring](src/packed.py) shares computation across English alternatives on a supported device.
- [Ranking](src/phrase_ranker.py) combines paraphrases and background calibration. [Benchmarking](src/benchmark.py) compares conditions and measures how often an absent target still produces a high-margin suggestion.
- [Personal enrollment](src/matcher.py) matches independently recorded examples. [Field testing](src/field_test.py) reserves each third recording for evaluation.

The fixed-bank result measures retrieval with the answer present. Free English translation is a separate, harder task. This module does not include a camera client, continuous segmentation, an online deployment or a trained checkpoint. Read [the research asset notices](THIRD_PARTY.md) before using external resources. Use is limited to noncommercial research with those assets.
