"""English A/B experiment orchestration.

Reference training stays in experiments/reference.py. This runner loads prepared
English reference data, fits a registered model on train and development only,
and scores the held-out test set once after the best development checkpoint
has been exported.
"""

import gc
import json
import math
import re
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from emotion_detection.datasets.english import (
    load_prepared_english_track_a,
    prepare_english_track_a,
    validate_english_enrichment,
)
from emotion_detection.datasets.goemotions import DEFAULT_MAX_EXAMPLES
from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS
from emotion_detection.evaluation.development import selected_development_record
from emotion_detection.evaluation.reference import (
    require_matching_test_fingerprint,
    require_unscored_run,
    reserve_heldout_evaluation,
    write_heldout_artifacts,
)
from emotion_detection.models.english import (
    DEFAULT_EARLY_STOPPING_PATIENCE,
    create_english_model,
    load_english_checkpoint,
    require_english_model,
    supported_english_tracks,
)
from emotion_detection.reference_baselines.tasks import task_for_track
from emotion_detection.reference_baselines.training import (
    resolve_training_monitor,
    validate_training_control,
    whole_epoch_count,
)
from emotion_detection.reference_baselines.transformer import resolve_device

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


@dataclass(frozen=True)
class EnglishTrainingOptions:
    """In-memory command options, not an external configuration framework."""

    model: str
    project_root: Path = field(default_factory=Path.cwd)
    track: str = "all"
    release: str = DEFAULT_RELEASE
    device: str = "auto"
    epochs: float = 2
    seed: int = 42
    run_id: str | None = None
    prepare_data: bool = False
    non_interactive: bool = False
    skip_test: bool = False
    enrichment: str | None = None
    enrichment_max_examples: int = DEFAULT_MAX_EXAMPLES
    bilstm_tokenizer: str | None = None
    enriched_data: Path | None = None
    learning_rate: float | None = None
    batch_size: int | None = None
    max_length: int = 256
    threshold: float | None = None
    local_files_only: bool = False
    monitor: str = "auto"
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float | None = None
    no_early_stopping: bool = False


def _validate_recipe(options, tracks):
    if options.learning_rate is not None and (
        not math.isfinite(options.learning_rate) or options.learning_rate <= 0
    ):
        raise ValueError("learning_rate must be positive and finite")
    for name in ("batch_size", "max_length"):
        value = getattr(options, name)
        if name == "batch_size" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if options.threshold is not None:
        if options.track == "b":
            raise ValueError("Track B uses argmax intensity classes, not --threshold")
        if not 0 <= options.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
    patience = options.early_stopping_patience
    min_delta = options.early_stopping_min_delta
    if options.no_early_stopping:
        if patience is not None or min_delta is not None:
            raise ValueError(
                "--no-early-stopping cannot be combined with patience or min-delta"
            )
    elif patience is None:
        patience = DEFAULT_EARLY_STOPPING_PATIENCE
    for track in tracks:
        validate_training_control(
            resolve_training_monitor(track, options.monitor),
            patience,
            0.0 if min_delta is None else min_delta,
            primary_metric=task_for_track(track).primary_metric,
        )


def _validate_run_id(run_id):
    if run_id is None:
        return
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be a simple name, not a path")


def _new_run_id(track):
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = uuid4().hex[:8]
    if track == "all":
        return f"english-suite-{stamp}-{suffix}"
    return f"english-track-{track}-{stamp}-{suffix}"


def _runs_root(options):
    return Path(options.project_root).resolve() / "output/runs"


def _cuda_peak_bytes(device):
    import torch

    if device != "cuda" or not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated())


def _reset_cuda_peak(device):
    import torch

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _release_memory():
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must be a JSON object")  # noqa: TRY004
    return value


def _read_history(run_dir):
    path = run_dir / "epoch_history.jsonl"
    if not path.is_file():
        raise ValueError("Training produced no development epoch records")
    history = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError("epoch_history.jsonl contains invalid JSON") from error
        if not isinstance(record, dict):
            raise ValueError(  # noqa: TRY004
                "epoch_history.jsonl records must be JSON objects"
            )
        history.append(record)
    return history


def _scores_match(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-12)


def _require_checkpoint(run_dir):
    checkpoint = run_dir / "checkpoint"
    exported = checkpoint.is_dir() and any(
        path.is_file() for path in checkpoint.rglob("*")
    )
    if not exported:
        raise RuntimeError("Training finished without an exported checkpoint")


def _require_development_selection(run_dir, monitor):
    history = _read_history(run_dir)
    best = selected_development_record(history, monitor)
    selected = _read_json(run_dir / "validation_report.json")
    if (
        selected.get("split") != "dev"
        or selected.get("monitor") != monitor
        or selected.get("direction") not in {"maximize", "minimize"}
    ):
        raise ValueError("Checkpoint selection must use the development monitor")
    if selected.get("epoch") != best["epoch"]:
        raise ValueError(
            "Selected checkpoint is not the best development epoch"
        )
    chosen = selected.get("metrics", {}).get(monitor)
    if chosen is None or not _scores_match(chosen, best["metrics"][monitor]):
        raise ValueError(
            "Selected checkpoint is not the best development score"
        )
    metrics = _read_json(run_dir / "metrics.json")
    recorded = metrics.get(f"eval_{monitor}")
    if recorded is None or not _scores_match(recorded, chosen):
        raise ValueError("metrics.json does not match the selected development report")
    return selected


def _inference_precision(model):
    precision = getattr(model, "inference_precision", "fp32")
    if precision not in {"fp32", "fp16", "bf16", "no"}:
        raise ValueError("inference_precision must be fp32, fp16, bf16, or no")
    return precision


def _write_metadata(
    run_dir,
    *,
    options,
    data,
    device,
    precision,
    selected,
    fit_seconds,
    fit_peak,
    test_seconds,
    test_peak,
):
    path = run_dir / "metadata.json"
    metadata = _read_json(path) if path.is_file() else {}
    training = metadata.get("training")
    if not isinstance(training, dict):
        training = {}
    peaks = [value for value in (fit_peak, test_peak) if value is not None]
    metadata.update(
        {
            "schema_version": 1,
            "experiment": "english",
            "track": options.track,
            "language": "eng",
            "model": options.model,
            "label_names": list(data.label_names),
            "seed": options.seed,
        }
    )
    metadata["data"] = {
        "train_rows": len(data.train),
        "validation_rows": len(data.dev),
        "validation_role": "dev",
        "provenance": data.metadata,
    }
    metadata["resources"] = {
        "device": device,
        "inference_precision": precision,
        "fit_seconds": fit_seconds,
        "fit_peak_vram_bytes": fit_peak,
        "test_seconds": test_seconds,
        "test_peak_vram_bytes": test_peak,
        "peak_vram_bytes": max(peaks) if peaks else None,
    }
    training.update(
        {
            "epochs": options.epochs,
            "seed": options.seed,
            "monitor": selected["monitor"],
            "monitor_direction": selected["direction"],
            "best_epoch": selected["epoch"],
            "global_step": selected.get("global_step"),
        }
    )
    training.setdefault("mixed_precision", "no" if precision == "fp32" else precision)
    metadata["training"] = training
    path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metadata


def _prediction_frame(test_data, predicted, names):
    if "id" not in predicted.columns:
        raise ValueError("Test predictions must include an id column")
    if predicted["id"].tolist() != test_data["id"].tolist():
        raise ValueError("Test predictions do not preserve input IDs/order")
    missing = [name for name in names if name not in predicted.columns]
    if missing:
        raise ValueError(
            "Test predictions are missing emotion columns: " + ", ".join(missing)
        )
    return predicted


def _evaluate_test(
    model, data, *, run_dir, device, precision, training_precision, selected
):
    names = tuple(data.label_names)
    expected = data.metadata.get("prepared_fingerprints", {}).get("test")
    fingerprint = require_matching_test_fingerprint(data.test, expected)
    predicted = _prediction_frame(data.test, model.predict(data.test), names)
    loss = getattr(model, "evaluation_loss", None)
    if loss is None or not math.isfinite(loss):
        raise ValueError("English models must set a finite evaluation_loss during predict")
    task = task_for_track(data.metadata["track"])
    labels = predicted[list(names)].to_numpy()
    report = task.report(task.targets(data.test, names), labels, names)
    report["metrics"]["loss"] = float(loss)
    report.update(
        {
            "schema_version": 1,
            "experiment": "english",
            "status": "completed",
            "split": "test",
            "checkpoint": "checkpoint",
            "epoch": selected.get("epoch"),
            "global_step": selected.get("global_step"),
            "monitor": selected["monitor"],
            "direction": selected["direction"],
            "selection_split": "dev",
            "track": data.metadata["track"],
            "threshold": getattr(model, "threshold", None),
            "rows": len(data.test),
            "data_fingerprint": fingerprint,
            "device": device,
            "inference_precision": precision,
            "training_precision": (
                "fp32" if training_precision in {None, "no"} else training_precision
            ),
        }
    )
    output = data.test[["id"]].copy()
    for name in names:
        output[name] = predicted[name].to_numpy()
    return write_heldout_artifacts(run_dir, report, output)


def _train_one(options, data, *, output_dir, run_id, device):
    monitor = resolve_training_monitor(options.track, options.monitor)
    model = None
    try:
        model = create_english_model(options.model, options, data)
        if tuple(getattr(model, "label_names", ())) != tuple(data.label_names):
            raise ValueError(
                "The model label order must match the prepared English schema"
            )
        print(
            f"Training english {options.track.upper()} / eng ({options.model}): "
            f"{len(data.train)} train, {len(data.dev)} dev; monitor={monitor}",
            flush=True,
        )
        _reset_cuda_peak(device)
        started = time.perf_counter()
        model.fit(
            data.train,
            data.dev,
            output_dir=output_dir,
            run_id=run_id,
            seed=options.seed,
            epochs=options.epochs,
            monitor=monitor,
            data_metadata=data.metadata,
        )
        fit_seconds = time.perf_counter() - started
        fit_peak = _cuda_peak_bytes(device)
        run_dir = Path(output_dir) / run_id
        written = Path(getattr(model, "run_dir", run_dir))
        if written.resolve() != run_dir.resolve():
            raise RuntimeError("Model wrote a different run directory than requested")
        _require_checkpoint(run_dir)
        selected = _require_development_selection(run_dir, monitor)
        precision = _inference_precision(model)
        metadata = _write_metadata(
            run_dir,
            options=options,
            data=data,
            device=device,
            precision=precision,
            selected=selected,
            fit_seconds=fit_seconds,
            fit_peak=fit_peak,
            test_seconds=None,
            test_peak=None,
        )
        if options.skip_test:
            return run_dir
        try:
            _reset_cuda_peak(device)
            test_started = time.perf_counter()
            with reserve_heldout_evaluation(run_dir):
                _evaluate_test(
                    model,
                    data,
                    run_dir=run_dir,
                    device=device,
                    precision=precision,
                    training_precision=metadata["training"]["mixed_precision"],
                    selected=selected,
                )
            test_seconds = time.perf_counter() - test_started
            test_peak = _cuda_peak_bytes(device)
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError(
                "Training completed; checkpoint saved under "
                f"{run_dir}. Final test evaluation failed: {error}"
            ) from error
        _write_metadata(
            run_dir,
            options=options,
            data=data,
            device=device,
            precision=precision,
            selected=selected,
            fit_seconds=fit_seconds,
            fit_peak=fit_peak,
            test_seconds=test_seconds,
            test_peak=test_peak,
        )
        return run_dir
    finally:
        del model
        _release_memory()


def _load_selected(options, tracks):
    from emotion_detection.datasets import (
        load_prepared_reference_dataset,
        prepare_reference_dataset,
    )
    from emotion_detection.datasets.acquisition import AcquisitionError

    if options.prepare_data:
        interactive = False if options.non_interactive else None
        for track in tracks:
            if track == "a":
                prepare_english_track_a(
                    project_root=options.project_root,
                    release=options.release,
                    interactive=interactive,
                    enrichment=options.enrichment,
                    max_examples=options.enrichment_max_examples,
                    seed=options.seed,
                )
                continue
            try:
                prepare_reference_dataset(
                    track,
                    "eng",
                    release=options.release,
                    project_root=options.project_root,
                    interactive=interactive,
                )
            except AcquisitionError as error:
                raise RuntimeError(str(error)) from error
    datasets = {}
    for track in tracks:
        if track == "a":
            datasets["a"] = load_prepared_english_track_a(
                project_root=options.project_root,
                release=options.release,
                enrichment=options.enrichment,
                enriched_data=options.enriched_data,
            )
            continue
        data = load_prepared_reference_dataset(
            track,
            "eng",
            release=options.release,
            project_root=options.project_root,
        )
        if (
            tuple(data.label_names) != ENGLISH_LABELS
            or data.metadata.get("track") != track
            or data.metadata.get("language") != "eng"
        ):
            raise ValueError(
                "English experiments require the prepared English "
                "anger, fear, joy, sadness, surprise schema"
            )
        datasets[track] = data
    return datasets


def evaluate_english_run(
    run_dir,
    *,
    project_root=None,
    device="auto",
    release=None,
) -> dict:
    """Score the exported development checkpoint once on prepared held-out test data.

    This never trains, never changes the selected checkpoint, and refuses to
    overwrite existing test artifacts. Use it after a --skip-test development run.
    """
    root = Path(project_root or Path.cwd()).resolve()
    run = Path(run_dir)
    if not run.is_absolute():
        run = (root / run).resolve()
    else:
        run = run.resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"English run directory does not exist: {run}")
    metadata = _read_json(run / "metadata.json")
    if metadata.get("experiment") != "english":
        raise ValueError("evaluate english requires an English experiment run directory")
    track = metadata.get("track")
    model_name = metadata.get("model")
    if track not in {"a", "b"} or not isinstance(model_name, str):
        raise ValueError("English run metadata must record track and model")
    monitor = resolve_training_monitor(
        track, metadata.get("training", {}).get("monitor", "auto")
    )
    validate_training_control(
        monitor, None, 0.0, primary_metric=task_for_track(track).primary_metric
    )
    selected = _require_development_selection(run, monitor)
    _require_checkpoint(run)
    require_unscored_run(run)

    provenance = metadata.get("data", {}).get("provenance", {})
    prepared_release = (
        release
        or provenance.get("release")
        or provenance.get("reference_release")
        or DEFAULT_RELEASE
    )
    from emotion_detection.datasets import load_prepared_reference_dataset

    data = load_prepared_reference_dataset(
        track,
        "eng",
        release=prepared_release,
        project_root=root,
    )
    if tuple(data.label_names) != tuple(metadata.get("label_names", ())):
        raise ValueError("Prepared label schema does not match the saved run")
    expected = provenance.get("prepared_fingerprints", {}).get("test")
    actual = data.metadata.get("prepared_fingerprints", {}).get("test")
    if not expected or expected != actual:
        raise ValueError(
            "Prepared test data does not match the run's recorded fingerprint"
        )

    resolved = resolve_device(device)
    model = None
    try:
        with reserve_heldout_evaluation(run):
            model = load_english_checkpoint(
                model_name, run / "checkpoint", device=resolved
            )
            precision = _inference_precision(model)
            _reset_cuda_peak(resolved)
            started = time.perf_counter()
            report = _evaluate_test(
                model,
                data,
                run_dir=run,
                device=resolved,
                precision=precision,
                training_precision=metadata.get("training", {}).get("mixed_precision"),
                selected=selected,
            )
            test_seconds = time.perf_counter() - started
            test_peak = _cuda_peak_bytes(resolved)
    finally:
        del model
        _release_memory()

    resources = metadata.get("resources")
    if not isinstance(resources, dict):
        resources = {}
    fit_peak = resources.get("fit_peak_vram_bytes")
    peaks = [value for value in (fit_peak, test_peak) if value is not None]
    resources.update(
        {
            "device": resolved,
            "inference_precision": precision,
            "test_seconds": test_seconds,
            "test_peak_vram_bytes": test_peak,
            "peak_vram_bytes": max(peaks) if peaks else resources.get("peak_vram_bytes"),
        }
    )
    metadata["resources"] = resources
    (run / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def train_english(options: EnglishTrainingOptions) -> Path:
    """Preflight English A/B data, then fit the registered model sequentially."""
    if options.track not in {"all", "a", "b"}:
        raise ValueError("Select track all, a, or b")
    validate_english_enrichment(
        options.track,
        "eng",
        enrichment=options.enrichment,
        enriched_data=options.enriched_data,
    )
    if not math.isfinite(options.epochs) or options.epochs <= 0:
        raise ValueError("epochs must be positive and finite")
    if not isinstance(options.seed, int) or isinstance(options.seed, bool):
        raise ValueError("seed must be an integer")  # noqa: TRY004
    _validate_run_id(options.run_id)
    require_english_model(options.model)
    if options.bilstm_tokenizer is not None:
        if options.model != "bilstm":
            raise ValueError("--bilstm-tokenizer requires --model bilstm")
        from emotion_detection.models.bilstm import validate_bilstm_tokenizer

        validate_bilstm_tokenizer(options.bilstm_tokenizer)
    if options.model == "bilstm":
        whole_epoch_count(options.epochs)
    tracks = ("a", "b") if options.track == "all" else (options.track,)
    _validate_recipe(options, tracks)
    supported = supported_english_tracks(options.model)
    unsupported = [track for track in tracks if track not in supported]
    if unsupported:
        allowed = ", ".join(track.upper() for track in supported)
        bad = ", ".join(track.upper() for track in unsupported)
        raise ValueError(
            f"English model {options.model!r} does not support track(s) {bad}; "
            f"supported: {allowed}"
        )
    device = resolve_device(options.device)
    run_id = options.run_id or _new_run_id(options.track)
    root = _runs_root(options)
    destination = root / run_id
    if destination.exists():
        raise FileExistsError("Requested run already exists; choose another --run-id")
    datasets = _load_selected(options, tracks)
    for track in tracks:
        print(
            f"Plan {track.upper()}: {len(datasets[track].train)} train; "
            f"selection={resolve_training_monitor(track, options.monitor)}",
            flush=True,
        )
    if options.track != "all":
        return _train_one(
            replace(options, track=tracks[0]),
            datasets[tracks[0]],
            output_dir=root,
            run_id=run_id,
            device=device,
        )

    destination.mkdir(parents=True, exist_ok=False)
    summary = {
        "schema_version": 1,
        "experiment": "english",
        "language": "eng",
        "model": options.model,
        "seed": options.seed,
        "status": "running",
        "tracks": {
            track: {
                "status": "pending",
                "metric": resolve_training_monitor(track, options.monitor),
                "selection_split": "dev",
            }
            for track in tracks
        },
    }

    def save_summary():
        (destination / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    save_summary()
    for track in tracks:
        entry = summary["tracks"][track]
        entry.update(
            status="running",
            checkpoint=f"{track}/checkpoint",
            test_skipped=options.skip_test,
        )
        save_summary()
        try:
            path = _train_one(
                replace(
                    options,
                    track=track,
                    threshold=None if track == "b" else options.threshold,
                ),
                datasets[track],
                output_dir=destination,
                run_id=track,
                device=device,
            )
            metrics = _read_json(path / "metrics.json")
            metadata = _read_json(path / "metadata.json")
            entry.update(
                status="completed",
                run=track,
                development_score=metrics[f"eval_{entry['metric']}"],
                resources=metadata["resources"],
            )
            if not options.skip_test:
                entry["test_metrics"] = _read_json(path / "test_metrics.json")
        except (
            OSError,
            ValueError,
            RuntimeError,
            ImportError,
            KeyboardInterrupt,
        ) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            entry.update(status=status, error=str(error) or type(error).__name__)
            summary["status"] = status
            save_summary()
            raise
        save_summary()
    summary["status"] = "completed"
    save_summary()
    return destination
