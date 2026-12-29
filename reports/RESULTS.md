# ASL short-phrase evaluation

**Final test · 73 clips from 66 videos.** Each clip is 1–5 seconds long. The model saw an already segmented pose sequence. No camera capture, automatic segmentation, speech playback or user-specific calibration was tested.

The selected 30-choice system ranked the intended phrase first 95.7% of the time and in the top three 97.4% of the time. It met the joint point-estimate target of 80% and 90%. These are retrieval rates with the answer present. When the target was removed, 8.5% of 30-choice lists still passed the margin test.

Without any phrase bank, both AI graders gave full credit to 21/73 translations (28.8%). This does not establish reliable open translation. Keep suggestions editable, allow rejection and reserve speech for explicit user action.

## Final comparison

Selected on validation only. The method code is `5-short25-calibrated`. The number is the count of paraphrases per intent, `ext` uses 25 external clips, and `short10` or `short25` uses that many independent development videos. The last part is the scoring method. Only the zero-variant diagnostic uses original captions. 73 distinct reference intents formed the final pool, with 0 failed queries kept in the denominator.

| Method | Top 1 of 10 | Top 3 of 10 | Top 1 of 30 | Top 3 of 30 |
|---|---:|---:|---:|---:|
| 3-ext-mean | 96.8% (93.7–99.1) | 99.7% (99.0–100.0) | 93.2% (88.2–97.2) | 98.3% (95.2–100.0) |
| 5-short25-mean | 97.0% (93.2–99.7) | 99.1% (97.7–100.0) | 95.4% (90.9–99.1) | 97.3% (93.1–100.0) |
| 5-short25-calibrated **selected** | 97.3% (93.8–99.8) | 99.5% (98.7–100.0) | 95.7% (91.3–99.1) | 97.4% (93.3–100.0) |
| 0-ext-mean | 98.0% (95.2–99.9) | 99.9% (99.6–100.0) | 96.0% (91.5–99.5) | 98.9% (96.6–100.0) |
| 5-ext-mean | 97.6% (94.7–99.5) | 99.8% (99.4–100.0) | 94.7% (90.3–98.4) | 98.6% (95.7–100.0) |
| 3-short10-mean | 96.5% (92.4–99.7) | 97.7% (94.2–100.0) | 95.2% (90.5–99.0) | 97.0% (92.8–100.0) |
| 5-short10-mean | 96.8% (93.1–99.6) | 99.1% (97.7–100.0) | 94.8% (90.3–98.6) | 97.3% (93.1–100.0) |

Parentheses show source-video bootstrap 95% intervals in percent. Each clip contributes its average over 200 lists. Repeated draws share a clip and do not count as independent recordings.

| Paired change from comparator | Top 1 of 30 | Top 3 of 30 |
|---|---:|---:|
| 3-ext-mean | +2.6 pp (+0.2 to +5.5) | -0.9 pp (-3.6 to +0.8) |
| 5-short25-mean | +0.3 pp (+0.0 to +0.9) | +0.1 pp (+0.0 to +0.3) |

The first comparison measures the whole change in setup. The matched mean comparator is `5-short25-mean`. A paired interval spanning zero leaves the direction of improvement uncertain. All changes are in percentage points.

## Margin check on the final test

| Bank | Correct and passes | Wrong and passes | Total passing | Target absent but passes |
|---|---:|---:|---:|---:|
| 10 | 90.3% | 0.0% | 90.3% | 6.5% |
| 30 | 89.3% | 0.0% | 89.3% | 8.5% |

The first three columns use all in-bank attempts. The last column uses separate simulations in which the target was excluded. Near-synonyms can remain. Passing the screen never authorizes speech.

## Final subgroups

| Subgroup | Clips | Top 1 of 30 | Top 3 of 30 | Full meaning without a bank |
|---|---:|---:|---:|---:|
| non_stock | 65 | 96.4% | 97.1% | 21.5% |
| stock | 8 | 90.4% | 100.0% | 87.5% |
| sec1to2 | 8 | 69.9% | 76.2% | 62.5% |
| sec2to3 | 22 | 98.4% | 100.0% | 45.5% |
| sec3to5 | 43 | 99.2% | 100.0% | 14.0% |
| has_digits | 10 | 95.9% | 100.0% | 50.0% |

The stock-phrase flag uses a fixed heuristic. The remaining clips may still include news material. Small groups are exploratory.

## Unprompted translation

| Split | Both graders gave full credit | Both at least partial | Same rating | Exact text after normalization | Standalone digits in order |
|---|---:|---:|---:|---:|---:|
| Validation | 72/216 · 33.3% (26.6–39.5) | 116/216 | 209/216 | 56/216 | 8/16 |
| Final | 21/73 · 28.8% (17.9–40.3) | 43/73 | 67/73 | 12/73 | 2/5 |

Validation word error rate was 71.0% for the first beam and 73.3% for the four-beam consensus. The frozen decoder was `first`. The final word error rate was 76.1%. The two AI grading passes used the same underlying model and may share biases. English captions may not fully represent what was signed. The standalone digit check omits numbers embedded in names and ignores number words.

## Development and validation

| Condition | Development top 1 of 30 | Development top 3 | Validation top 1 of 30 | Validation top 3 |
|---|---:|---:|---:|---:|
| 3-ext-mean | 79.8% | 89.2% | 80.7% | 87.1% |
| 3-short10-mean | 86.7% | 91.5% | 85.7% | 92.6% |
| 3-short25-mean | 87.4% | 92.0% | 86.5% | 93.1% |
| 5-ext-mean | 81.4% | 89.3% | 81.5% | 88.7% |
| 5-short10-mean | 88.1% | 91.7% | 87.0% | 92.9% |
| 5-short25-mean | 88.5% | 92.0% | 87.5% | 93.5% |

Development used 162 non-formulaic clips from the previous study, with in-domain backgrounds drawn from the other source-video fold. Validation used all 216 clips. The selected scoring method reached 89.2% top 1 and 94.0% top 3 on validation. Do not subtract scores across splits to claim improvement.

Matching one enrollment recording per phrase directly in encoder space gave 25/28 top 1 and 26/28 top 3 among 11 recurring phrases. Only one ordinary phrase had repeated recordings. The two-reference comparison covered four formulaic phrases. It cannot establish the benefit of personal enrollment.

## Latency from saved poses

| Wordings × choices | CPU median / p95 | Packed Apple GPU median / p95 |
|---|---:|---:|
| 3 × 10 | 424 / 487 ms | 96 / 107 ms |
| 5 × 10 | 641 / 687 ms | 107 / 133 ms |
| 3 × 30 | 873 / 943 ms | 136 / 152 ms |
| 5 × 30 | 1482 / 1628 ms | 213 / 226 ms |

These are warmed, local timings on the same 12 development clips per condition. Inputs are cached poses and the background has already been computed. The CPU ran on two threads while other computation was active. The GPU implementation packs tokens into a shared masked decoder pass. Treat the times as rough estimates under different loads. They exclude waiting for the signer, camera, pose extraction, startup, network and speech.

See [methods](../METHODS.md) for sampling, tuning, grading and limitations and [the field protocol](../FIELD_TEST.md) for the independent user pilot.
