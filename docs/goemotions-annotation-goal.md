# Stage 2 goal: GoEmotions annotation for English Track A

Create a training-only set of **1,000 human-annotated GoEmotions comments** to
test whether adding them improves English Track A classification. Label the
presence of **anger, fear, joy, sadness, and surprise** independently. A comment
can express multiple target emotions or none. Flag unclear comments for review
so ambiguity is distinct from a definite all-negative label. This task uses
human annotation and does not include intensity ratings.

The [pinned English Track A release](../reports/results/sections/data.tex#L57)
has 5,651 examples: 2,768 train, 116 development, and 2,767 test. The prepared
reference data retain 2,762 training examples after overlap removal; adding
1,000 comments would increase the training set by about 36%.

## 1. Prepare the annotation pool

- Pin the GoEmotions release and record the selection rules, sampling seed, and
  source IDs. Draw the pilot from the same pool intended for the full set.
- Remove duplicate texts and overlaps with all English Track A splits so the
  extra training examples are new and the evaluation sets stay fixed.
- Give annotators a CSV with stable `id` and `text` columns. Keep the original
  GoEmotions labels out of the annotation interface.

## 2. Build the terminal annotation app

- Accept the subset CSV path as a command-line argument. Ask for the annotator's
  name on first launch and remember it locally.
- Show one comment at a time. Shuffle the examples separately for each
  annotator to reduce sequence bias, and preserve that order across restarts.
- Save each submission immediately to a CSV named for the subset and annotator,
  such as `goemotions_pilot_alex.csv`. Record the sample ID, five binary
  labels, and a `needs_review` flag. Resume without losing progress or
  recording the same ID twice.

## 3. Run a 100-comment pilot

- Draft short annotation guidelines with examples of multiple target emotions,
  no target emotion, and ambiguous text. Have two teammates independently label
  **the same 100 comments**, in different randomized orders and without seeing
  each other's labels.
- Before resolving disagreements, report the percentage of comments with any
  label disagreement, per-emotion raw agreement and Cohen's kappa where defined,
  and positive counts for each annotator. Track annotation time to estimate the
  workload for the full set.
- Review common disagreements and refine the guidelines as needed. Resolve
  disagreements by discussion, with the third teammate adjudicating unresolved
  cases. Preserve the independent labels separately from the resolved labels.

## 4. Finish and publish

- Aim for **1,000 usable comments total**. Count pilot comments toward that
  target once their labels are checked against the final guidelines. If the
  guidelines change substantially, double-label a fresh batch to measure
  agreement under the revised rules. Split the remaining annotation work
  between teammates.
- Publish finalized labels and source IDs, the guidelines, an agreement summary,
  a datasheet, license and attribution information, and a script to reconstruct
  the subset from the pinned source. Keep annotator names in local working files.
- Compare the same model trained **with and without** the extra comments on the
  unchanged English Track A development and test splits. Use development data for
  model selection.
