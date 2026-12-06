# Track A annotator

An offline terminal app for labeling English summaries with anger, fear, joy,
sadness, and surprise. Build or run it with **Go 1.26 or newer**.

From `tools/track-a-annotator/`:

```text
go run . --practice-only --training-pack /path/to/training.csv
```

Practice-only mode needs only the training pack. It stops at practice completion,
without starting a live session. To start or resume live annotation, supply the
live subset CSV instead of `--practice-only`:

```text
go run . --training-pack /path/to/training.csv /path/to/webis_tldr_pilot.csv
```

The app asks for your name the first time and remembers it. Annotators sharing
an OS account should each pass a different `--state-dir DIR`. Use the same
training pack and state directory in both modes to carry practice progress
into live annotation.

## Input files

- **Live subset:** A UTF-8 CSV with `id,text` columns. IDs must be unique and
  nonempty. Add an optional `translated_text` column for a translation of each
  summary. Blank translations are allowed.
- **Training pack:** Your coordinator supplies a local UTF-8 CSV with this
  header:

  ```csv
  kind,id,text,anger,fear,joy,sadness,surprise,explanation
  ```

  Include exactly 35 `practice` rows and 15 `example` rows, with distinct IDs
  and texts, `0`/`1` gold labels, and a short explanation for each item. Use
  only the pinned English Track A **training** split. Cover all five emotions
  and include several multi-emotion and all-negative cases. Keep live pilot
  summaries, development items, and test items out of the training pack. The
  app validates the CSV structure; the coordinator verifies source provenance.
  `translated_text` is also optional for practice items.

See the [frozen Track A annotation inputs](../../data/annotation/track-a/)
for the pilot, training pack, and runnable commands.

To build a pack from already prepared English Track A data, run from the
repository root with an OpenAI-compatible judge that supports JSON responses:

```bash
uv run --locked python -m emotion_detection.datasets.annotation_candidates \
  data/processed/annotation/training-pack.csv --judge-model YOUR_MODEL
```

Set `OPENAI_API_KEY` for the default hosted endpoint, or use `--judge-base-url`
to select another compatible endpoint. The script sends candidate text only,
then compares the judge's independent labels with the original five labels.
It skips unclear items and disagreements, saving accepted items and their
explanations until there are 15 worked examples and 35 practice items. An
interrupted or incomplete run retains its accepted rows in a `.partial` file;
use a new output path to start another run.

The `focus` column shows which emotion each item was selected to cover. It is
not shown in the app. The judge screens the Track A training pack only; live
Webis summaries are annotated by people.

## Annotating

The interface uses side-by-side panes in wide terminals and stacks them in
narrower windows. The minimum terminal size is **36 columns × 14 rows**.

- Use the **arrow keys** to move between controls and **Space** to toggle the
  focused checkbox. Select any combination of the five emotions, or explicitly
  choose **No target emotion**. **Enter** submits from either pane. Progress
  advances only after the submission is saved. The next item retains keyboard
  focus, with a blank answer.
- **Tab** or **Shift+Tab** switches panes. In the reading pane, **↑/↓** scrolls
  and **Home/End** jumps to the beginning or end. **Page Up/Page Down** scrolls
  the text from either pane.
- When a translation is supplied, **t** switches between it and the original.
  Each item opens with the original. Press **c** to copy the full text of the
  displayed version. If the native clipboard is unavailable, copying requires
  a terminal that allows clipboard writes (OSC 52).
- The annotation view shows guidelines inline when there is room. Press **g**
  to open the full guide and **g** or **Esc** to return to the same draft. Both
  guides are in English for the original text and Russian for the translated
  text.
- During practice, **e** opens all 15 worked examples in a scrollable document;
  **e** or **Esc** restores the previous view, including its reading position
  and any draft. Round review shows missed items by default. Press **f** to
  toggle between missed items and all items. For each missed item, compare
  your submitted answer with the gold labels and read the explanation.
  The retry round shows the text again with blank checkboxes. Confirm the
  final review to save completion. If you supplied a live subset, press
  **Enter** at the ready screen to start or resume live annotation.
- In live annotation, toggle **Needs review** independently of your
  best-effort labels. The flag alone does not count as an answer.
- **q** or **Ctrl+C** quits. Submitted answers survive restarts; unsubmitted
  selections do not. In the name field, **q** is ordinary text.

## Resolve disagreements

After both annotators have finished, supply their CSVs, an AI assessment CSV,
and the original batch. This mode does not require practice or call an AI
service.

```bash
go run . resolve --annotator-a /path/to/a.csv --annotator-b /path/to/b.csv \
  --ai /path/to/ai.csv --output /path/to/resolved.csv /path/to/batch.csv
```

The batch provides `id,text` and optional Russian `translated_text`. Both human
files must use `id,anger,fear,joy,sadness,surprise,needs_review`. The AI file
uses the same columns plus `explanation` at the end. Each assessment file
must contain one row per batch ID; the assessment row order does not matter.
Five zeros mean **No target emotion**, independently of `needs_review`.

The reviewer sees human disagreements and items flagged by either human.
Unflagged human agreements carry through automatically, even if the AI differs.
Use **↑/↓** and **Space** to select one of A, B, or AI, then **Enter** to save.
`!` marks **Needs review**. Use **e** to read the full AI explanation, **t** to
switch between the original and translation if available, and **c** to copy
the current text.

The output preserves batch order and adds a `source` column to the human
schema (`consensus`, `annotator_a`, `annotator_b`, or `ai`). Each decision
carries over both the labels and review flag from the chosen assessment.
Pending decisions are omitted until saved. Run the same command with the
same inputs and output path to resume. Keep `resolved.csv.inputs.json`
alongside the output so the app can verify the inputs on resume.

## Local results

The app defaults to the OS user configuration directory under `track-a-annotator/`
(for example, `~/.config/track-a-annotator/` on Linux). Under that directory:

- `annotations/subset-<subset>/<subset>_<annotator>.csv` is updated on every live
  submission. Its columns are `id,anger,fear,joy,sadness,surprise,needs_review`;
  labels and the review flag are `0` or `1`. The app shows the full path at
  completion. Only this CSV is needed for collecting labels.
- The adjacent `<subset>_<annotator>_sessions.csv` records the UTC start and end,
  elapsed seconds (including breaks), and number of submissions per live session.
  Timing starts when live annotation opens and stops at completion or exit.
  The timing row is written on exit; abrupt process termination can lose it.

The app keeps each annotator's shuffled order and practice progress locally. Keep
the state directory intact while annotating. Use a distinct subset filename for
each new batch. Adding or changing only `translated_text` preserves live progress.
If an older session rejects an updated CSV, open live annotation once with the
original CSV to update its saved fingerprint, then reopen with the translated
version. Editing or replacing the training pack starts new practice progress.

Run the synthetic tests with `go test ./...` from this directory.
