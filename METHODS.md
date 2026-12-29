# Evaluation design

## What a hit means

For phrase retrieval the correct intent is in the list. Each clip is already segmented and is between one and five seconds long. A reference caption defines its English target. AI writers see only the English and write five alternatives, with the first three used for the smaller set. The original caption is excluded from all paraphrased scoring. A separate original-caption condition is diagnostic. Similar wording and near-duplicate meanings can still make the benchmark easier or harder than a personal bank.

For each clip, sample 9 or 29 different distractors without replacement and repeat 200 times. Use the same seeded draws across conditions. A clip's score is the fraction of its lists where the intended phrase ranks first or in the top three. Ties count against the target. Missing or failed queries count as misses. The score averages the clips. Repeated draws provide more stable estimates for a clip and do not increase the number of people or clips studied.

The separate open translation test gives the decoder only a motion encoding. The English reference never enters that path. Two independent AI grading passes see only anonymous English pairs. Full credit requires both to agree that the whole meaning survives with no material additions, including names, numbers, polarity and questions. Partial credit is reported separately. These raters can share biases. Neither can verify signing against the original footage.

## Splits and inference

- Development used the existing 200 clips. The paraphrase comparison and contrastive fit used 162 non-formulaic examples covering 161 intents. Cross-video enrollment was assessed separately on repeated phrases. It is not a test of a user's own recordings.
- Validation used 216 clips. All parameter selection and thresholds ended here.
- A single final pass used the remaining 73 clips. No source video crosses splits. The local study runner checked the frozen manifest and created an exclusive start marker. That runner stays with the private data. The reusable benchmark functions do not enforce a one-time run. Each query provides one pose encoding for the bank and the unprompted decoder. Comparisons come from the same forward scores. Inference consumes whole clips and has no end-of-sentence detector.
- The model is MoGloss setting B with frozen motion and text weights. Each input uses single-person COCO-WholeBody keypoints, joint confidence and the same 207-dimensional pose convention. No additional training shards are required.
- Repeated normalized captions share an intent within a split. A secondary heuristic flags known TV phrases, named news channels and recurring program openings or sign-offs. Remaining clips are a proxy for less formulaic language. They are not a representative sample of daily communication.
- A fixed duration breakdown uses 1 to under 2, 2 to under 3, and 3 to 5 seconds. Digit diagnostics compare Arabic numeral strings in order. The standalone subset excludes digits embedded in words or names. Neither check measures all signed numbers or whether a quantity was attached to the correct event.

## Candidate scores

For each wording, subtract its mean background log likelihood from the query log likelihood and divide by the square root of its token count. Average per intent for the reference system. The original comparison uses three wordings and 25 external FLORES clips. For short-clip calibration on validation and final data, take the first 10 or 25 unique development videos in a seeded shuffle. This is same-domain calibration, with no claims about the signer.

The validation grid crosses three or five wordings, three backgrounds and four scoring methods. The alternatives use a median, a standardized gain, or a linear combination of 12 score statistics. The last variant fits a contrastive softmax on development examples only. Each correct intent competes with all others in the development bank. No intent IDs or order features are used. This leaves the base model unchanged.

The selection score gives 50% to top 1 and 25% to top 3 for 30 choices, then 15% to top 1 and 10% to top 3 for 10 choices. Within 0.002 of the maximum, prefer fewer wordings, fewer calibration clips, then the mean scorer and alphabetical order. The final comparison includes a mean scorer with the same number of wordings and the same background as the selected method. It separates the effect of the scorer from the whole change in setup.

The prespecified point-estimate targets for 30 choices are at least 80% top 1 and 90% top 3. Report the result and 95% percentile intervals by resampling source videos 2,000 times. Paired changes use the identical video resamples and candidate draws. A point estimate over the line does not establish that performance will generalize.

## When the intended phrase is missing

Set a threshold per bank size and method at the 20th percentile of the winning margin among correct validation predictions. Include only positive margins. The in-bank correct and incorrect acceptance rates use **all attempts** as denominator. Out-of-bank simulations exclude the target, then draw a full 10 or 30 other intents. Some may have similar meanings. The reported false acceptance rate measures how often the margin test passes in that setting. The user still needs a way to reject all suggestions and type. Never speak automatically.

## Free translation

The first output of deterministic four-beam search, capped at 64 generated tokens, is the baseline. A second candidate maximizes summed token multiset F1 against the same four beams. It replaces the first output only if validation word error rate falls without a lower mean F1. Token metrics inform that decision. They cannot certify that a sentence is correct. Identical reference and hypothesis pairs share a blind rating and retain their full denominators.

## Reuse

The scoring and selection code is in [benchmark.py](src/benchmark.py). Use synthetic tests to validate the implementation, then evaluate on separately consented recordings. The repository intentionally excludes individual scores, wordings, captions, pose arrays, grading sheets and learned parameters. Reproducing the historical percentages requires the original local research assets. Do not treat this holdout as fresh data in a future study.
