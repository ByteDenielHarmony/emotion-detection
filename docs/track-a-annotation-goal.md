# Stage 2 goal: Webis-TLDR-17 annotation for English Track A

Pilot an emotion-annotation dataset built from the author-written summaries in
[Webis-TLDR-17](https://doi.org/10.5281/zenodo.1043504). Start with **100
summaries** and, if the pilot supports it, scale to **1,000 usable
human-annotated summaries** for English Track A training.

Label the presence of **anger, fear, joy, sadness, and surprise** independently
using only the summary, which is also the text the model will receive. A
summary can express multiple target emotions or none. Flag unclear summaries
for review so ambiguity is distinct from a definite all-negative label. This
task uses human annotation and does not include intensity ratings.

The [pinned English Track A release](../reports/results/sections/data.tex#L57)
has 5,651 examples: 2,768 train, 116 development, and 2,767 test. The prepared
reference data retain 2,762 training examples after overlap removal; adding
1,000 summaries would increase the training set by about 36%.

## 1. Prepare the annotation pool

- Use the `summary` field from the pinned Webis-TLDR-17 release. Remove empty
  and duplicate summaries and overlaps with all English Track A splits.
- Mix random summaries across subreddits with summaries selected using simple
  emotion cues to improve coverage of rarer emotions. Record the selection
  rules, sampling seed, and source IDs. Cues guide sampling only.
- Give annotators a CSV with stable `id` and `text` columns. Show only the
  summary text, without the full post, author name, or sampling cues.

## 2. Build the terminal annotation app and training mode

- Accept the subset CSV path as a command-line argument. Ask for the annotator's
  name on first launch and remember it locally.
- **Practice.** Curate a fixed set of examples from the original English
  Track A training split, with several positive examples for each emotion and
  examples with multiple emotions or none. Show each example without its gold
  labels. If the annotator submits an incorrect combination, ask them to try
  again without revealing any correct labels. Show the gold labels and a brief
  explanation only after the annotator gets all five decisions right.
- **Qualification.** After practice, give the annotator a separate set of
  previously unseen Track A training examples that covers all five emotions.
  Agree on the pass criterion before the pilot and score the first submitted
  answer for each item. Give only an overall pass/fail result, with no answer
  key. If the annotator does not pass, let them return to practice and then try
  a fresh qualification set. Keep the Track A development and test splits out
  of both modes.
- **Live annotation.** Unlock it only after the annotator passes qualification,
  and remember their qualification status across restarts. Keep practice and
  qualification responses separate from the live CSV.
- Show one summary at a time. Shuffle the live examples separately for each
  annotator to reduce sequence bias, and preserve that order across restarts.
- Save each live submission immediately to a CSV named for the subset and
  annotator, such as `webis_tldr_pilot_alex.csv`. Record the sample ID, five
  binary labels, and a `needs_review` flag. Resume without losing progress or
  recording the same ID twice.

## 3. Run a 100-summary pilot

- Draft short annotation guidelines with examples of multiple target emotions,
  no target emotion, and summaries that lack enough context. Have two qualified
  teammates independently label **the same 100 summaries** in different
  randomized orders and without seeing each other's labels.
- Before resolving disagreements, report the percentage of summaries with any
  label disagreement, per-emotion raw agreement and Cohen's kappa where defined,
  and positive counts for each annotator. Track how many summaries are unclear
  on their own and how long annotation takes.
- Review common disagreements and refine the guidelines as needed. Resolve
  disagreements by discussion, with the third teammate adjudicating unresolved
  cases. Preserve the independent labels separately from the resolved labels.
- Use agreement, usable positives per emotion, and workload to decide whether
  to scale and whether to adjust the sampling mix.

## 4. Finish and publish

- Aim for **1,000 usable summaries total**. Count pilot summaries toward that
  target once their labels are checked against the final guidelines. If the
  guidelines change substantially, double-label a fresh batch to measure
  agreement under the revised rules. Split the remaining annotation work
  between teammates.
- Publish finalized labels and source IDs, the guidelines, an agreement summary,
  a datasheet, and a script to reconstruct the subset. Include the Webis-TLDR-17
  attribution and CC BY 4.0 license information. Keep annotator names in local
  working files.
- Compare the same model trained **with and without** the extra summaries on the
  unchanged English Track A development and test splits. Use development data for
  model selection.

## GoEmotions enrichment option

Keep GoEmotions available as a separate training-data experiment using its
existing labels projected onto the five Track A emotions. Reannotation of
GoEmotions is not part of the Webis pilot. If a later run combines the two
sources, check for duplicates between them as well as against the Track A
splits.
