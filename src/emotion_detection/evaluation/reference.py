"""One-shot held-out evaluation after a reference model has been selected/saved.

Receives data in memory; dataset acquisition and loading are deliberately absent.
Test outcomes never update thresholds, model weights, or checkpoint selection.
"""

import json
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from emotion_detection._file_lock import exclusive_file_lock
from emotion_detection.datasets.reference_types import (
    prepared_fingerprint as test_frame_fingerprint,
)
from emotion_detection.evaluation.reporting import format_classification_report
from emotion_detection.reference_baselines.tasks import task_for_track
from emotion_detection.reference_baselines.transformer import resolve_precision

TEST_ARTIFACTS = ("test_metrics.json", "test_report.json", "test_predictions.csv")


def require_matching_test_fingerprint(frame, expected) -> str:
    """Refuse a test frame that is not the one recorded for this run."""
    fingerprint = test_frame_fingerprint(frame)
    if not expected or fingerprint != expected:
        raise ValueError(
            "Test data does not match the selected run's recorded fingerprint"
        )
    return fingerprint


def require_unscored_run(run: Path) -> None:
    if any((run / name).exists() for name in TEST_ARTIFACTS):
        raise FileExistsError(
            "Final test artifacts already exist; refusing to overwrite or rescore"
        )


@contextmanager
def reserve_heldout_evaluation(run: Path):
    """Reserve a run from before test inference through publication."""
    require_unscored_run(run)
    with ExitStack() as stack:
        try:
            stack.enter_context(exclusive_file_lock(run / ".test-evaluation.lock"))
        except BlockingIOError as error:
            raise FileExistsError(
                "Final test evaluation is already in progress"
            ) from error
        require_unscored_run(run)
        yield


def write_heldout_artifacts(
    run_dir, report, predictions, *, extra_predictions=None, print_report=True
):
    """Publish the three test files exclusively, rolling back a failed write."""
    run = Path(run_dir)
    require_unscored_run(run)
    metrics_json = json.dumps(report["metrics"], indent=2, allow_nan=False) + "\n"
    report_json = json.dumps(report, indent=2, allow_nan=False) + "\n"
    created = []
    complete = False
    try:
        for name, payload in zip(
            TEST_ARTIFACTS[:2], (metrics_json, report_json), strict=True
        ):
            path = run / name
            with path.open("x", encoding="utf-8") as stream:
                created.append(path)
                stream.write(payload)
        tables = {TEST_ARTIFACTS[2]: predictions, **(extra_predictions or {})}
        for name, table in tables.items():
            path = run / name
            with path.open("x", encoding="utf-8", newline="") as stream:
                created.append(path)
                table.to_csv(stream, index=False, lineterminator="\n")
        complete = True
    finally:
        if not complete:
            for path in reversed(created):
                path.unlink(missing_ok=True)
    if print_report:
        print(
            format_classification_report(
                report, heading="Held-out test metrics - selected checkpoint"
            ),
            flush=True,
        )
    return report


def evaluate_reference_test(classifier, test_data, *, batch_size=2):
    """Evaluate the selected model once and save separate, non-overwriting files."""
    run = Path(classifier.run_dir)
    with reserve_heldout_evaluation(run):
        return _evaluate_reference_test(
            classifier, test_data, run, batch_size=batch_size
        )


def _evaluate_reference_test(classifier, test_data, run, *, batch_size):
    checkpoint = run / "checkpoint"
    if not (checkpoint / "config.json").is_file() or not any(
        (checkpoint / name).is_file()
        for name in ("model.safetensors", "model.safetensors.index.json")
    ):
        raise ValueError("Final test evaluation requires an exported best checkpoint")
    saved = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    track = saved.get("track", "a")
    task = task_for_track(track)
    names = tuple(classifier.label_names)
    if (
        saved["label_names"] != list(names)
        or saved["threshold"] != classifier.threshold
    ):
        raise ValueError(
            "Use the saved checkpoint's label order and threshold for testing"
        )
    task.validate(test_data, names)
    expected = saved["data"]["provenance"].get("prepared_fingerprints", {}).get("test")
    fingerprint = require_matching_test_fingerprint(test_data, expected)

    training = saved["training"]
    weights = None
    if track != "b":
        all_names = saved.get("model_label_names", list(names))
        all_weights = np.asarray(training["positive_class_weights"], dtype=np.float32)
        if (
            all_weights.shape != (len(all_names),)
            or not np.isfinite(all_weights).all()
            or (all_weights < 0).any()
        ):
            raise ValueError("Invalid training class weights in checkpoint metadata")
        weights = torch.tensor(all_weights[[all_names.index(name) for name in names]])
    device = next(classifier.model.parameters()).device.type
    training_precision = training["mixed_precision"]
    precision = (
        resolve_precision(training_precision, "cuda") if device == "cuda" else "no"
    )
    context = nullcontext()
    if precision != "no":
        context = torch.autocast(
            "cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16
        )
    with context:
        logits_frame = classifier.predict_logits(test_data, batch_size=batch_size)
    if logits_frame["id"].tolist() != test_data["id"].tolist():
        raise ValueError("Test predictions do not preserve input IDs/order")
    logits = torch.tensor(
        logits_frame[list(task.output_names(names))].to_numpy(), dtype=torch.float32
    )
    if not torch.isfinite(logits).all():
        raise ValueError("Test logits contain non-finite values")
    predicted = task.decode(logits.numpy(), len(names), saved["threshold"])
    targets = task.targets(test_data, names)
    report = task.report(targets, predicted, names)
    # Same task objective as validation, evaluated stably from logits once.
    report["metrics"]["loss"] = float(
        task.loss(logits, torch.from_numpy(targets), weights)
    )
    best_checkpoint = training.get("best_checkpoint")
    best_step = (
        int(Path(best_checkpoint).name.split("-")[-1]) if best_checkpoint else None
    )
    report.update(
        {
            "schema_version": 1,
            "status": "completed",
            "split": "test",
            "checkpoint": "checkpoint",
            "epoch": training.get("best_epoch"),
            "global_step": best_step,
            "monitor": training.get("monitor", "macro_f1"),
            "direction": "minimize"
            if training.get("monitor") == "loss"
            else "maximize",
            "selection_split": saved.get("data", {}).get("validation_role", "dev"),
            "track": track,
            "threshold": saved["threshold"],
            "rows": len(test_data),
            "data_fingerprint": fingerprint,
            "device": device,
            "inference_precision": precision,
            "training_precision": training_precision,
        }
    )
    predictions = test_data[["id"]].copy()
    for index, name in enumerate(names):
        predictions[name] = predicted[:, index]
    return write_heldout_artifacts(run, report, predictions)
