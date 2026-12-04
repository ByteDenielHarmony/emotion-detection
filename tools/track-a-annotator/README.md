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
  nonempty. The app displays only the `text` field.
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
  Keep the live subset and training pack in local working files.

## Annotating

- Press **1–5** to toggle any combination of emotions, or **0** for no target
  emotion. Press **Enter** to submit. Use **↑/↓** or **Page Up/Page Down** to
  scroll long text.
- During practice, press **e** to open the worked examples, **←/→** to browse
  them, and **e** or **Esc** to return to the same draft. After each practice round, the
  app shows gold labels and explanations for the correct answers. Missed items
  return in the next round. Once all 35 are correct, confirm the final review
  to save completion. If you launched with a live subset, press Enter at the
  ready screen to start live annotation. There is no separate qualification.
- During live annotation, press **r** to mark a summary as needing review
  alongside your best-effort labels. With no emotion selected, use **0** to
  confirm the all-zero label combination before submitting.
- Press **q** or **Ctrl+C** to quit. Submitted answers survive restarts;
  unsubmitted selections do not.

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
each new batch; a changed CSV with the same subset name cannot resume the old
session. Editing or replacing the training pack starts new practice progress.

Run the synthetic tests with `go test ./...` from this directory.
