# Stage 2 goal: Webis-TLDR-17 annotation for English Track A

Pilot an emotion-annotation dataset built from the author-written summaries in
[Webis-TLDR-17](https://doi.org/10.5281/zenodo.1043504). Start with **100
summaries** and, if the pilot supports it, scale to **1,000 usable
human-annotated summaries** for English Track A training.

Label the presence of **anger, fear, joy, sadness, and surprise** independently
using only the summary, which is also the text the model will receive. Label
the speaker's emotion when wording, tone, or a reaction supports it. A summary
can express multiple target emotions or none. Mark **Needs review** when a
second reasonable reading would change the selected labels. If confident
none apply, choose **No target emotion** without flagging it. This task uses
human annotation and does not include intensity ratings.

The [pinned English Track A release](../reports/results/stage1/sections/data.tex#L57)
has 5,651 examples: 2,768 train, 116 development, and 2,767 test. The prepared
reference data retain 2,762 training examples after overlap removal; adding
1,000 summaries would increase the training set by about 36%.

## 1. Prepare the annotation pool

- Use the `summary` field from the pinned Webis-TLDR-17 release. Remove empty
  and duplicate summaries and overlaps with all English Track A splits.
- Draw 50 summaries broadly and 10 per target emotion from predefined
  subreddit pools, with at most five summaries per subreddit across the pilot.
  Treat subreddit as a sampling hint. Do not inspect summaries or use emotion
  words to decide which ones to draw. Record the rules, seed, and source IDs.
- Give annotators a CSV with stable `id` and `text` columns and an optional
  `translated_text` column. Show the summary or its translation, without the
  full post, author name, or sampling cues.

## 2. Train annotators with the terminal app

- Run the [Track A annotator](../tools/track-a-annotator/) with the coordinator's
  training pack and `--practice-only` to train before the live subset is ready.
  Supply the subset CSV for live annotation. The app remembers the annotator's
  name and practice progress across both modes.
- **Practice.** Curate 35 practice items and 15 distinct worked examples from
  the pinned English Track A training split, with several positives for each
  emotion and cases with multiple emotions or none. Keep development and test
  items out of the pack. The worked examples are available on demand with gold
  labels and explanations. The practice items start unlabeled. Annotators
  submit any combination of the five emotions, or explicitly choose none.
  After the round, review shows missed items by default with the annotator's
  answer, gold labels, and explanation. Annotators can switch to all items
  to see feedback for correct answers too. Missed items return in the next
  round with blank checkboxes and no answer key. For close calls, explain why
  a plausible alternative was excluded; revisit items with more than one
  defensible answer.
- **Live annotation.** Unlock it when all 35 practice items have been answered
  correctly. Save practice progress across restarts, separately from live
  labels. There is no separate qualification test.
- Show one summary at a time. Shuffle the live examples separately for each
  annotator to reduce sequence bias, and preserve that order across restarts.
- Save each live submission immediately to a CSV named for the subset and
  annotator, such as `webis_tldr_pilot_alex.csv`. Record the sample ID, five
  binary labels, and a `needs_review` flag. Resume without losing progress or
  recording the same ID twice. Record elapsed time in a separate local session log.

## 3. Run a 100-summary pilot

- Draft short annotation guidelines with examples of multiple target emotions,
  no target emotion, and summaries that lack enough context. Have two teammates
  complete practice, then independently label **the same 100 summaries** in
  different randomized orders and without seeing each other's labels.
- Before resolving disagreements, report the percentage of summaries with any
  label disagreement, per-emotion raw agreement and Cohen's kappa where defined,
  and positive counts for each annotator. Track how many summaries are unclear
  on their own and how long annotation takes.
- Review common disagreements and refine the guidelines as needed. Resolve
  disagreements by discussion, with the third teammate adjudicating unresolved
  cases. The optional [resolution mode](../tools/track-a-annotator/README.md#resolve-disagreements)
  records choices among the two human submissions and a supplied AI assessment.
  Preserve the independent labels separately from the resolved labels.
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
