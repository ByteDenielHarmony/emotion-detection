"""Joint English A+B experiment orchestration (presence + intensity)."""

from __future__ import annotations

import gc
import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

from emotion_detection.datasets.joint import (
    intensity_targets,
    load_prepared_joint_dataset,
    presence_targets,
)
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.evaluation.metrics import (
    intensity_diagnostics,
    multilabel_diagnostics,
)
from emotion_detection.evaluation.reporting import format_classification_report
from emotion_detection.models.joint_modernbert import (
    DEFAULT_MONITOR_BY_OBJECTIVE,
    MONITORS_BY_OBJECTIVE,
    JointModernBert,
    default_monitor_for_objective,
    experiment_for_objective,
    joint_score,
    objective_from_experiment,
    resolve_objective,
)

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_JOINT_EXPERIMENTS = {
    "joint-ab",
    "joint-ab-presence",
    "joint-ab-intensity",
}


@dataclass(frozen=True)
class JointTrainingOptions:
    project_root: Path = field(default_factory=Path.cwd)
    device: str = "auto"
    epochs: float = 2
    seed: int = 42
    run_id: str | None = None
    skip_test: bool = False
    monitor: str | None = None
    objective: str = "joint"


@dataclass(frozen=True)
class JointCompareOptions:
    project_root: Path = field(default_factory=Path.cwd)
    joint_run: Path = field(default_factory=Path)
    presence_run: Path = field(default_factory=Path)
    intensity_run: Path = field(default_factory=Path)
    device: str = "auto"
    run_id: str | None = None


def _resolve_device(device):
    import torch

    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _require_run_id(run_id, *, prefix="joint-ab"):
    if run_id is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        return f"{prefix}-{stamp}-{uuid4().hex[:8]}"
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be a simple name, not a path")
    return run_id


def _release_memory():
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_run(path, *, project_root) -> Path:
    root = Path(project_root).resolve()
    run = Path(path)
    if not run.is_absolute():
        run = (root / run).resolve()
    else:
        run = run.resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"Joint run directory does not exist: {run}")
    return run


def _read_run_metadata(run: Path) -> dict:
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("experiment") not in _JOINT_EXPERIMENTS:
        raise ValueError(f"Not a joint experiment run: {run}")
    return metadata


def _objective_of_run(metadata: dict) -> str:
    if metadata.get("objective") is not None:
        return resolve_objective(metadata["objective"])
    return objective_from_experiment(metadata.get("experiment"))


def train_joint(options: JointTrainingOptions) -> Path:
    """Fit joint or single-head ModernBERT on prepared joint A+B data."""
    root = Path(options.project_root).resolve()
    device = _resolve_device(options.device)
    if not math.isfinite(options.epochs) or options.epochs <= 0:
        raise ValueError("epochs must be positive and finite")
    objective = resolve_objective(options.objective)
    monitor = options.monitor
    if monitor is None:
        monitor = default_monitor_for_objective(objective)
    elif monitor not in MONITORS_BY_OBJECTIVE[objective]:
        raise ValueError(
            f"monitor {monitor!r} is incompatible with objective {objective!r}"
        )
    prefix = {
        "joint": "joint-ab",
        "presence": "joint-presence",
        "intensity": "joint-intensity",
    }[objective]
    run_id = _require_run_id(options.run_id, prefix=prefix)
    data = load_prepared_joint_dataset(project_root=root)
    if tuple(data.label_names) != ENGLISH_LABELS:
        raise ValueError("Joint experiment requires the English five-emotion schema")

    model = JointModernBert(device=device, seed=options.seed, objective=objective)
    started = time.perf_counter()
    try:
        model.fit(
            data.train,
            data.dev,
            output_dir=root / "output/runs",
            run_id=run_id,
            seed=options.seed,
            epochs=options.epochs,
            monitor=monitor,
            data_metadata=data.metadata,
        )
        fit_seconds = time.perf_counter() - started
        run_dir = root / "output/runs" / run_id
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        resources = metadata.get("resources")
        if not isinstance(resources, dict):
            resources = {}
        resources.update(
            {
                "device": device,
                "fit_seconds": fit_seconds,
                "test_seconds": None,
            }
        )
        metadata["resources"] = resources
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if not options.skip_test:
            evaluate_joint_run(run_dir, project_root=root, device=device)
        return run_dir
    finally:
        del model
        _release_memory()


def _build_test_report(
    *,
    metadata,
    objective,
    predicted,
    frame,
    fingerprint,
    device,
    evaluation_loss,
):
    presence_true = presence_targets(frame, ENGLISH_LABELS)
    intensity_true = intensity_targets(frame, ENGLISH_LABELS)
    metrics = {"loss": float(evaluation_loss)}
    presence_report = None
    intensity_report = None
    if objective in {"joint", "presence"}:
        presence_pred = predicted[
            [f"{name}_present" for name in ENGLISH_LABELS]
        ].to_numpy()
        presence_report = multilabel_diagnostics(
            presence_true, presence_pred, ENGLISH_LABELS
        )
        metrics.update(presence_report["metrics"])
    if objective in {"joint", "intensity"}:
        intensity_pred = predicted[
            [f"{name}_intensity" for name in ENGLISH_LABELS]
        ].to_numpy()
        intensity_report = intensity_diagnostics(
            intensity_true, intensity_pred, ENGLISH_LABELS
        )
        metrics.update(
            {
                key: value
                for key, value in intensity_report["metrics"].items()
                if key not in metrics
            }
        )
    if "macro_f1" in metrics and "pearson" in metrics:
        metrics["joint_score"] = joint_score(metrics["macro_f1"], metrics["pearson"])
    report = {
        "schema_version": 1,
        "experiment": experiment_for_objective(objective),
        "objective": objective,
        "status": "completed",
        "split": "test",
        "checkpoint": "checkpoint",
        "monitor": metadata.get("training", {}).get(
            "monitor", DEFAULT_MONITOR_BY_OBJECTIVE[objective]
        ),
        "direction": "maximize"
        if metadata.get("training", {}).get("monitor", "loss") != "loss"
        else "minimize",
        "selection_split": "dev",
        "track": "joint",
        "threshold": metadata.get("threshold", 0.5),
        "rows": len(frame),
        "data_fingerprint": fingerprint,
        "device": device,
        "metrics": metrics,
        "label_names": list(ENGLISH_LABELS),
    }
    if presence_report is not None:
        report["presence"] = {
            "metrics": presence_report["metrics"],
            "confusion_matrices": presence_report["confusion_matrices"],
            "support": presence_report["support"],
        }
    if intensity_report is not None:
        report["intensity"] = {
            "metrics": intensity_report["metrics"],
            "confusion_matrices": intensity_report["confusion_matrices"],
            "support": intensity_report["support"],
            "undefined_correlations": intensity_report.get(
                "undefined_correlations", []
            ),
        }
    output = frame[["id"]].copy()
    for name in ENGLISH_LABELS:
        if f"{name}_present" in predicted.columns:
            output[f"{name}_present"] = predicted[f"{name}_present"]
        if f"{name}_intensity" in predicted.columns:
            output[f"{name}_intensity"] = predicted[f"{name}_intensity"]
    return report, output, presence_report, intensity_report


def evaluate_joint_run(
    run_dir,
    *,
    project_root=None,
    device="auto",
) -> dict:
    """Score a saved joint/single-head checkpoint once on prepared joint test data."""
    root = Path(project_root or Path.cwd()).resolve()
    run = _resolve_run(run_dir, project_root=root)
    metadata = _read_run_metadata(run)
    objective = _objective_of_run(metadata)
    if any(
        (run / name).exists()
        for name in ("test_metrics.json", "test_report.json", "test_predictions.csv")
    ):
        raise FileExistsError(
            "Final test artifacts already exist; refusing to overwrite or rescore"
        )

    data = load_prepared_joint_dataset(project_root=root)
    expected = (
        metadata.get("data", {})
        .get("provenance", {})
        .get("prepared_fingerprints", {})
        .get("test")
    )
    actual = data.metadata.get("prepared_fingerprints", {}).get("test")
    if not expected or expected != actual:
        raise ValueError(
            "Prepared joint test data does not match the run's recorded fingerprint"
        )

    resolved = _resolve_device(device)
    model = None
    started = time.perf_counter()
    try:
        model = JointModernBert.load(run / "checkpoint", device=resolved)
        predicted = model.predict(data.test)
        report, output, presence_report, intensity_report = _build_test_report(
            metadata=metadata,
            objective=objective,
            predicted=predicted,
            frame=data.test,
            fingerprint=actual,
            device=resolved,
            evaluation_loss=model.evaluation_loss,
        )
        artifacts = (
            run / "test_metrics.json",
            run / "test_report.json",
            run / "test_predictions.csv",
        )
        if any(path.exists() for path in artifacts):
            raise FileExistsError(
                "Final test artifacts already exist; refusing to overwrite or rescore"
            )
        artifacts[0].write_text(
            json.dumps(report["metrics"], indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        artifacts[1].write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        output.to_csv(artifacts[2], index=False, mode="x", lineterminator="\n")
        metrics = report["metrics"]
        if presence_report is not None:
            print(
                format_classification_report(
                    {
                        "metrics": {
                            **presence_report["metrics"],
                            "loss": metrics["loss"],
                        },
                        "label_names": list(ENGLISH_LABELS),
                        "support": presence_report["support"],
                        "confusion_matrices": presence_report["confusion_matrices"],
                        "monitor": "macro_f1",
                        "direction": "maximize",
                        "split": "test",
                        "epoch": None,
                        "global_step": None,
                    },
                    heading=(
                        "Held-out joint presence metrics"
                        + (
                            f" (joint_score={metrics['joint_score']:.4f})"
                            if "joint_score" in metrics
                            else ""
                        )
                    ),
                ),
                flush=True,
            )
        if intensity_report is not None:
            print(
                format_classification_report(
                    {
                        "metrics": {
                            **intensity_report["metrics"],
                            "loss": metrics["loss"],
                        },
                        "label_names": list(ENGLISH_LABELS),
                        "support": intensity_report["support"],
                        "confusion_matrices": intensity_report["confusion_matrices"],
                        "undefined_correlations": intensity_report.get(
                            "undefined_correlations", []
                        ),
                        "monitor": "pearson",
                        "direction": "maximize",
                        "split": "test",
                        "epoch": None,
                        "global_step": None,
                    },
                    heading="Held-out joint intensity metrics",
                ),
                flush=True,
            )
        test_seconds = time.perf_counter() - started
        resources = metadata.get("resources")
        if not isinstance(resources, dict):
            resources = {}
        resources["test_seconds"] = test_seconds
        metadata["resources"] = resources
        (run / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return report
    finally:
        del model
        _release_memory()


def _score_frame(model, frame):
    predicted = model.predict(frame)
    return predicted, float(model.evaluation_loss)


def _metrics_from_predictions(frame, predicted):
    presence_true = presence_targets(frame, ENGLISH_LABELS)
    intensity_true = intensity_targets(frame, ENGLISH_LABELS)
    presence_pred = predicted[[f"{name}_present" for name in ENGLISH_LABELS]].to_numpy()
    intensity_pred = predicted[
        [f"{name}_intensity" for name in ENGLISH_LABELS]
    ].to_numpy()
    presence_report = multilabel_diagnostics(
        presence_true, presence_pred, ENGLISH_LABELS
    )
    intensity_report = intensity_diagnostics(
        intensity_true, intensity_pred, ENGLISH_LABELS
    )
    metrics = {
        **presence_report["metrics"],
        **{
            key: value
            for key, value in intensity_report["metrics"].items()
            if key not in presence_report["metrics"]
        },
        "joint_score": joint_score(
            presence_report["metrics"]["macro_f1"],
            intensity_report["metrics"]["pearson"],
        ),
    }
    return metrics, presence_report, intensity_report


def _combine_separate_predictions(presence_pred, intensity_pred):
    if list(presence_pred["id"]) != list(intensity_pred["id"]):
        raise ValueError("Separate presence/intensity predictions are not row-aligned")
    combined = presence_pred[["id"]].copy()
    for name in ENGLISH_LABELS:
        combined[f"{name}_present"] = presence_pred[f"{name}_present"]
        combined[f"{name}_intensity"] = intensity_pred[f"{name}_intensity"]
    return combined


def _read_saved_test_predictions(run: Path) -> pd.DataFrame:
    path = run / "test_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing test predictions: {path}")
    return pd.read_csv(path)


def compare_joint_separate(options: JointCompareOptions) -> Path:
    """Development comparison of joint vs separate presence/intensity models.

    Also records held-out metrics from existing test artifacts when all three
    runs already have them (no new test scoring).
    """
    root = Path(options.project_root).resolve()
    device = _resolve_device(options.device)
    joint_run = _resolve_run(options.joint_run, project_root=root)
    presence_run = _resolve_run(options.presence_run, project_root=root)
    intensity_run = _resolve_run(options.intensity_run, project_root=root)
    joint_meta = _read_run_metadata(joint_run)
    presence_meta = _read_run_metadata(presence_run)
    intensity_meta = _read_run_metadata(intensity_run)
    if _objective_of_run(joint_meta) != "joint":
        raise ValueError("--joint-run must be a joint objective run")
    if _objective_of_run(presence_meta) != "presence":
        raise ValueError("--presence-run must be a presence objective run")
    if _objective_of_run(intensity_meta) != "intensity":
        raise ValueError("--intensity-run must be an intensity objective run")

    data = load_prepared_joint_dataset(project_root=root)
    for meta, label in (
        (joint_meta, "joint"),
        (presence_meta, "presence"),
        (intensity_meta, "intensity"),
    ):
        expected = (
            meta.get("data", {})
            .get("provenance", {})
            .get("prepared_fingerprints", {})
            .get("dev")
        )
        actual = data.metadata.get("prepared_fingerprints", {}).get("dev")
        if not expected or expected != actual:
            raise ValueError(
                f"{label} run development fingerprint does not match prepared joint data"
            )

    run_id = _require_run_id(options.run_id, prefix="joint-compare")
    out = root / "output/runs" / run_id
    if out.exists():
        raise FileExistsError(f"Run directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)

    models = {}
    try:
        models["joint"] = JointModernBert.load(joint_run / "checkpoint", device=device)
        models["presence"] = JointModernBert.load(
            presence_run / "checkpoint", device=device
        )
        models["intensity"] = JointModernBert.load(
            intensity_run / "checkpoint", device=device
        )
        joint_pred, _ = _score_frame(models["joint"], data.dev)
        presence_pred, _ = _score_frame(models["presence"], data.dev)
        intensity_pred, _ = _score_frame(models["intensity"], data.dev)
        separate_pred = _combine_separate_predictions(presence_pred, intensity_pred)
        joint_metrics, _, _ = _metrics_from_predictions(data.dev, joint_pred)
        separate_metrics, _, _ = _metrics_from_predictions(data.dev, separate_pred)
        presence_only = multilabel_diagnostics(
            presence_targets(data.dev, ENGLISH_LABELS),
            presence_pred[[f"{name}_present" for name in ENGLISH_LABELS]].to_numpy(),
            ENGLISH_LABELS,
        )["metrics"]
        intensity_only = intensity_diagnostics(
            intensity_targets(data.dev, ENGLISH_LABELS),
            intensity_pred[
                [f"{name}_intensity" for name in ENGLISH_LABELS]
            ].to_numpy(),
            ENGLISH_LABELS,
        )["metrics"]
    finally:
        models.clear()
        _release_memory()

    comparison = {
        "schema_version": 1,
        "experiment": "joint-ab-compare",
        "split": "dev",
        "selection_split": "dev",
        "device": device,
        "runs": {
            "joint": str(joint_run),
            "presence": str(presence_run),
            "intensity": str(intensity_run),
        },
        "metrics": {
            "joint": {
                "joint_score": joint_metrics["joint_score"],
                "macro_f1": joint_metrics["macro_f1"],
                "pearson": joint_metrics["pearson"],
            },
            "separate": {
                "joint_score": separate_metrics["joint_score"],
                "macro_f1": separate_metrics["macro_f1"],
                "pearson": separate_metrics["pearson"],
                "presence_macro_f1": presence_only["macro_f1"],
                "intensity_pearson": intensity_only["pearson"],
            },
            "delta_joint_minus_separate": {
                "joint_score": joint_metrics["joint_score"]
                - separate_metrics["joint_score"],
                "macro_f1": joint_metrics["macro_f1"] - separate_metrics["macro_f1"],
                "pearson": joint_metrics["pearson"] - separate_metrics["pearson"],
            },
        },
        "data_fingerprint": data.metadata.get("prepared_fingerprints", {}).get("dev"),
    }

    test_paths = [
        run / "test_metrics.json"
        for run in (joint_run, presence_run, intensity_run)
    ]
    if all(path.is_file() for path in test_paths):
        joint_test = json.loads(test_paths[0].read_text(encoding="utf-8"))
        presence_test_pred = _read_saved_test_predictions(presence_run)
        intensity_test_pred = _read_saved_test_predictions(intensity_run)
        separate_test_pred = _combine_separate_predictions(
            presence_test_pred, intensity_test_pred
        )
        separate_test_metrics, _, _ = _metrics_from_predictions(
            data.test, separate_test_pred
        )
        comparison["test"] = {
            "source": "existing_test_artifacts",
            "joint": {
                "joint_score": joint_test["joint_score"],
                "macro_f1": joint_test["macro_f1"],
                "pearson": joint_test["pearson"],
            },
            "separate": {
                "joint_score": separate_test_metrics["joint_score"],
                "macro_f1": separate_test_metrics["macro_f1"],
                "pearson": separate_test_metrics["pearson"],
            },
            "delta_joint_minus_separate": {
                "joint_score": joint_test["joint_score"]
                - separate_test_metrics["joint_score"],
                "macro_f1": joint_test["macro_f1"] - separate_test_metrics["macro_f1"],
                "pearson": joint_test["pearson"] - separate_test_metrics["pearson"],
            },
        }

    (out / "comparison.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": "joint-ab-compare",
                "track": "joint",
                "language": "eng",
                "device": device,
                "runs": comparison["runs"],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        "\nJoint vs separate (development)\n"
        f"joint      joint_score={joint_metrics['joint_score']:.4f} "
        f"macro_f1={joint_metrics['macro_f1']:.4f} "
        f"pearson={joint_metrics['pearson']:.4f}\n"
        f"separate   joint_score={separate_metrics['joint_score']:.4f} "
        f"macro_f1={separate_metrics['macro_f1']:.4f} "
        f"pearson={separate_metrics['pearson']:.4f}\n"
        f"delta(j-s) joint_score="
        f"{comparison['metrics']['delta_joint_minus_separate']['joint_score']:.4f}",
        flush=True,
    )
    return out
