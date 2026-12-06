# English Track A annotation inputs

- `webis-pilot-v1.csv` is the frozen 100-summary pilot drawn from the
  [Webis-TLDR-17 Corpus, v1](https://doi.org/10.5281/zenodo.1043504), by
  Shahbaz Syed, Michael Völske, Martin Potthast, and Benno Stein. The source
  release is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The pilot includes only project IDs and the original summary text. The
  per-item sampling record is held separately until both annotators submit.
- [`webis-round-01.csv`](../../processed/webis-tldr-17/round-01/webis-round-01.csv)
  contains 250 summaries from the same Webis release, with original English
  text and Russian translations.
- `training-pack-v2.csv` contains 15 worked examples and 35 practice items
  from the [pinned SemEval-2025 Task 11 English Track A training split](https://github.com/emotion-analysis-project/SemEval2025-Task11/blob/44ddc04d0fcf2ee90c5e4caf531d4d0fa36b755a/task-dataset/semeval-2025-task11-dataset/track_a/train/eng.csv).
  It preserves the original texts and labels and adds explanations for
  onboarding. Version 2 replaces four items whose explanations counted
  emotions belonging to someone other than the speaker. The pinned
  [SemEval terms](https://github.com/emotion-analysis-project/SemEval2025-Task11/blob/44ddc04d0fcf2ee90c5e4caf531d4d0fa36b755a/README.md#competition-rules-and-terms)
  restrict redistribution of the source data to third parties.

Run the [annotator](../../../tools/track-a-annotator/) from
`tools/track-a-annotator/`. To practice before opening the batch:

```bash
go run . --practice-only \
  --training-pack ../../data/annotation/track-a/training-pack-v2.csv
```

To start or resume round-one live annotation:

```bash
go run . --training-pack ../../data/annotation/track-a/training-pack-v2.csv \
  ../../data/processed/webis-tldr-17/round-01/webis-round-01.csv
```

Press **t** during annotation to switch between English and Russian. Switching
from training pack version 1 starts fresh practice. Use the same state
directory and batch CSV to resume previously saved live annotations.
