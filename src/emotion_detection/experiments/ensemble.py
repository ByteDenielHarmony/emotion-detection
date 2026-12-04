"""English Track A probability ensembles with development-only threshold selection.

Member sigmoid probabilities are regenerated from exported checkpoints (or loaded
from cached probability tables). Hard label CSVs alone are not used as soft scores.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS
from emotion_detection.evaluation.metrics import multilabel_diagnostics
from emotion_detection.evaluation.reporting import format_classification_report
from emotion_detection.reference_baselines.tasks import BinaryEmotionTask

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_THRESHOLD_GRID = tuple(round(value, 2) for value in np.arange(0.05, 1.0, 0.05))


@dataclass(frozen=True)
class EnsembleMember:
    name: str
    checkpoint: Path
    kind: str  # xlm-roberta | modernbert | bilstm


@dataclass(frozen=True)
class EnglishEnsembleOptions:
    project_root: Path
    modernbert_run: Path
    bilstm_run: Path
    xlm_roberta_checkpoint: Path | None = None
    device: str = "auto"
    release: str = DEFAULT_RELEASE
    run_id: str | None = None
    threshold_grid: tuple[float, ...] = _THRESHOLD_GRID
    probabilities_dir: Path | None = None


def _resolve(path: Path, root: Path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _require_run_id(run_id: str | None) -> str:
    if run_id is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        return f"ensemble-a-{stamp}-{uuid4().hex[:8]}"
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be a simple name, not a path")
    return run_id


def _checkpoint_of_english_run(run_dir: Path) -> Path:
    checkpoint = run_dir / "checkpoint"
    if not (checkpoint / "metadata.json").is_file():
        raise FileNotFoundError(f"English run is missing checkpoint metadata: {run_dir}")
    return checkpoint


def _load_member_model(member: EnsembleMember, *, device: str):
    if member.kind == "xlm-roberta":
        from emotion_detection.reference_baselines import load_reference_model

        model = load_reference_model(member.checkpoint, device=device)
        if getattr(model, "track", None) != "a":
            raise ValueError("XLM-RoBERTa ensemble member must be a Track A checkpoint")
        if tuple(model.label_names) != ENGLISH_LABELS:
            raise ValueError(
                "XLM-RoBERTa checkpoint label order must match the English schema"
            )
        return model
    if member.kind == "modernbert":
        from emotion_detection.models.modernbert import ModernBertTrackA

        return ModernBertTrackA.load(member.checkpoint, device=device)
    if member.kind == "bilstm":
        from emotion_detection.models.bilstm import BiLstmTrackA

        return BiLstmTrackA.load(member.checkpoint, device=device)
    raise ValueError(f"Unsupported ensemble member kind: {member.kind}")


def _validate_probability_frame(
    predicted: pd.DataFrame, *, reference_ids: list | None = None
) -> pd.DataFrame:
    if list(predicted.columns)[:1] != ["id"]:
        raise ValueError("Probability frame must start with an id column")
    names = list(ENGLISH_LABELS)
    missing = [name for name in names if name not in predicted.columns]
    if missing:
        raise ValueError("Probability frame missing emotions: " + ", ".join(missing))
    ordered = predicted[["id", *names]].copy()
    if reference_ids is not None and ordered["id"].tolist() != reference_ids:
        raise ValueError("Probability predictions do not preserve input IDs/order")
    values = ordered[names].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Probability predictions contain non-finite values")
    if (values < 0).any() or (values > 1).any():
        raise ValueError("Sigmoid probabilities must lie in [0, 1]")
    return ordered.reset_index(drop=True)


def _probability_frame(model, frame: pd.DataFrame) -> pd.DataFrame:
    if hasattr(model, "predict_proba"):
        predicted = model.predict_proba(frame)
    else:
        raise TypeError(f"{type(model).__name__} does not implement predict_proba")
    return _validate_probability_frame(predicted, reference_ids=frame["id"].tolist())


def _load_probability_csv(path: Path, *, reference_ids: list) -> pd.DataFrame:
    table = pd.read_csv(path)
    return _validate_probability_frame(table, reference_ids=reference_ids)


def align_probability_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Assert identical IDs and English emotion order across members."""
    if not tables:
        raise ValueError("At least one probability table is required")
    names = list(ENGLISH_LABELS)
    reference_name, reference = next(iter(tables.items()))
    reference_ids = reference["id"].tolist()
    if list(reference.columns) != ["id", *names]:
        raise ValueError(
            f"{reference_name} probability columns must be id plus {list(ENGLISH_LABELS)}"
        )
    aligned = {}
    for name, table in tables.items():
        if list(table.columns) != ["id", *names]:
            raise ValueError(
                f"{name} probability columns must be id plus {list(ENGLISH_LABELS)}"
            )
        if table["id"].tolist() != reference_ids:
            raise ValueError(
                f"{name} sample IDs are not aligned with {reference_name}"
            )
        aligned[name] = table.reset_index(drop=True)
    return aligned


def average_probabilities(
    tables: dict[str, pd.DataFrame], members: tuple[str, ...]
) -> pd.DataFrame:
    aligned = align_probability_tables({name: tables[name] for name in members})
    names = list(ENGLISH_LABELS)
    stacked = np.stack(
        [aligned[name][names].to_numpy(dtype=np.float64) for name in members], axis=0
    )
    mean = stacked.mean(axis=0)
    result = aligned[members[0]][["id"]].copy()
    for index, emotion in enumerate(names):
        result[emotion] = mean[:, index]
    return result


def decode_probabilities(probabilities: pd.DataFrame, threshold: float) -> np.ndarray:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    values = probabilities[list(ENGLISH_LABELS)].to_numpy(dtype=np.float64)
    return (values >= threshold).astype(int)


def select_threshold(
    probabilities: pd.DataFrame,
    targets: np.ndarray,
    *,
    grid: tuple[float, ...] = _THRESHOLD_GRID,
) -> tuple[float, dict]:
    """Maximize development macro-F1 over a shared probability threshold."""
    if not grid:
        raise ValueError("threshold grid must be nonempty")
    best_threshold = None
    best_report = None
    best_score = -math.inf
    for threshold in grid:
        predicted = decode_probabilities(probabilities, threshold)
        report = multilabel_diagnostics(targets, predicted, ENGLISH_LABELS)
        score = report["metrics"]["macro_f1"]
        if score > best_score or (
            math.isclose(score, best_score) and best_threshold is not None and threshold < best_threshold
        ):
            best_score = score
            best_threshold = float(threshold)
            best_report = report
    assert best_threshold is not None and best_report is not None
    return best_threshold, best_report


def _binary_errors(targets: np.ndarray, predicted: np.ndarray) -> dict[str, np.ndarray]:
    truth = targets.astype(bool)
    pred = predicted.astype(bool)
    return {
        "false_positive": (~truth) & pred,
        "false_negative": truth & (~pred),
        "error": truth != pred,
    }


def anger_error_overlap(
    targets: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    emotion_index: int,
) -> dict:
    """Development-set anger FP/FN counts and pairwise overlaps."""
    columns = {}
    for name, predicted in predictions.items():
        errors = _binary_errors(targets[:, emotion_index], predicted[:, emotion_index])
        columns[name] = errors
    def count(mask):
        return int(np.count_nonzero(mask))

    pairwise = {}
    names = list(predictions)
    for left in names:
        for right in names:
            if left >= right:
                continue
            pairwise[f"{left}__{right}"] = {
                "false_positive_overlap": count(
                    columns[left]["false_positive"] & columns[right]["false_positive"]
                ),
                "false_negative_overlap": count(
                    columns[left]["false_negative"] & columns[right]["false_negative"]
                ),
                "error_overlap": count(
                    columns[left]["error"] & columns[right]["error"]
                ),
                "false_positive_union": count(
                    columns[left]["false_positive"] | columns[right]["false_positive"]
                ),
                "false_negative_union": count(
                    columns[left]["false_negative"] | columns[right]["false_negative"]
                ),
            }
    return {
        "emotion": "anger",
        "support": int(targets[:, emotion_index].sum()),
        "models": {
            name: {
                "false_positives": count(columns[name]["false_positive"]),
                "false_negatives": count(columns[name]["false_negative"]),
                "errors": count(columns[name]["error"]),
            }
            for name in names
        },
        "pairwise": pairwise,
    }


def _member_specs(options: EnglishEnsembleOptions, root: Path) -> list[EnsembleMember]:
    modernbert_run = _resolve(options.modernbert_run, root)
    bilstm_run = _resolve(options.bilstm_run, root)
    members = []
    if options.xlm_roberta_checkpoint is not None:
        members.append(
            EnsembleMember(
                "xlm-roberta",
                _resolve(options.xlm_roberta_checkpoint, root),
                "xlm-roberta",
            )
        )
    members.extend(
        [
            EnsembleMember(
                "modernbert",
                _checkpoint_of_english_run(modernbert_run),
                "modernbert",
            ),
            EnsembleMember(
                "bilstm", _checkpoint_of_english_run(bilstm_run), "bilstm"
            ),
        ]
    )
    return members


def _ensemble_variants(member_names: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    """Return (without_bilstm, with_bilstm, selection_rule)."""
    names = set(member_names)
    if "xlm-roberta" in names and "modernbert" in names and "bilstm" in names:
        return (
            ("xlm-roberta", "modernbert"),
            ("xlm-roberta", "modernbert", "bilstm"),
            "keep BiLSTM only if three-model dev macro-F1 strictly exceeds RoBERTa+ModernBERT",
        )
    if "modernbert" in names and "bilstm" in names and "xlm-roberta" not in names:
        return (
            ("modernbert",),
            ("modernbert", "bilstm"),
            "keep BiLSTM only if ModernBERT+BiLSTM dev macro-F1 strictly exceeds ModernBERT alone",
        )
    raise ValueError(
        "Ensemble members must be modernbert+bilstm, or xlm-roberta+modernbert+bilstm"
    )


def _variant_name(members: tuple[str, ...]) -> str:
    if members == ("modernbert",):
        return "modernbert"
    return "+".join(members)


def _load_prepared_dev(root: Path, release: str):
    from emotion_detection.datasets import load_prepared_reference_dataset

    data = load_prepared_reference_dataset(
        "a", "eng", release=release, project_root=root
    )
    if tuple(data.label_names) != ENGLISH_LABELS:
        raise ValueError("Prepared English Track A schema mismatch")
    return data


def run_english_ensemble(options: EnglishEnsembleOptions) -> Path:
    """Fit thresholds on development probabilities only; never score the test set."""
    root = Path(options.project_root).resolve()
    run_id = _require_run_id(options.run_id)
    run_dir = root / "output/runs" / run_id
    if run_dir.exists():
        raise FileExistsError("Requested run already exists; choose another --run-id")

    members = _member_specs(options, root)
    cached_dir = (
        None
        if options.probabilities_dir is None
        else _resolve(options.probabilities_dir, root)
    )
    data = _load_prepared_dev(root, options.release)
    reference_ids = data.dev["id"].tolist()
    targets = BinaryEmotionTask().targets(data.dev, ENGLISH_LABELS)
    run_dir.mkdir(parents=True, exist_ok=False)
    probability_dir = run_dir / "probabilities"
    probability_dir.mkdir()

    tables = {}
    member_sources = {}
    individual_reports = {}
    individual_predictions = {}
    individual_thresholds = {}
    for member in members:
        cached = None if cached_dir is None else cached_dir / f"{member.name}_dev.csv"
        if cached is not None and cached.is_file():
            probabilities = _load_probability_csv(cached, reference_ids=reference_ids)
            member_sources[member.name] = f"cached:{cached}"
        else:
            if not (member.checkpoint / "metadata.json").is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint metadata for {member.name}: {member.checkpoint}. "
                    "Stage 1 XLM-RoBERTa needs the exported Track A checkpoint directory "
                    "(weights + metadata), not the results-only zip. "
                    "Alternatively pass --probabilities-dir with "
                    f"{member.name}_dev.csv."
                )
            model = _load_member_model(member, device=options.device)
            try:
                probabilities = _probability_frame(model, data.dev)
            finally:
                del model
            member_sources[member.name] = f"checkpoint:{member.checkpoint}"
        path = probability_dir / f"{member.name}_dev.csv"
        probabilities.to_csv(path, index=False, lineterminator="\n")
        tables[member.name] = probabilities
        threshold, report = select_threshold(
            probabilities, targets, grid=options.threshold_grid
        )
        predicted = decode_probabilities(probabilities, threshold)
        individual_thresholds[member.name] = threshold
        individual_reports[member.name] = {
            **report,
            "threshold": threshold,
            "split": "dev",
            "monitor": "macro_f1",
            "direction": "maximize",
            "member": member.name,
        }
        individual_predictions[member.name] = predicted
        print(
            format_classification_report(
                {
                    **individual_reports[member.name],
                    "epoch": None,
                    "global_step": None,
                },
                heading=f"Development metrics - {member.name}",
            ),
            flush=True,
        )

    tables = align_probability_tables(tables)
    without_bilstm, with_bilstm, selection_rule = _ensemble_variants(tuple(tables))

    base_probs = average_probabilities(tables, without_bilstm)
    base_threshold, base_report = select_threshold(
        base_probs, targets, grid=options.threshold_grid
    )
    base_predicted = decode_probabilities(base_probs, base_threshold)
    base_score = base_report["metrics"]["macro_f1"]
    base_name = _variant_name(without_bilstm)
    print(
        format_classification_report(
            {
                **base_report,
                "threshold": base_threshold,
                "split": "dev",
                "monitor": "macro_f1",
                "direction": "maximize",
                "epoch": None,
                "global_step": None,
            },
            heading=f"Development metrics - {base_name}",
        ),
        flush=True,
    )

    mixed_probs = average_probabilities(tables, with_bilstm)
    mixed_threshold, mixed_report = select_threshold(
        mixed_probs, targets, grid=options.threshold_grid
    )
    mixed_predicted = decode_probabilities(mixed_probs, mixed_threshold)
    mixed_score = mixed_report["metrics"]["macro_f1"]
    mixed_name = _variant_name(with_bilstm)
    print(
        format_classification_report(
            {
                **mixed_report,
                "threshold": mixed_threshold,
                "split": "dev",
                "monitor": "macro_f1",
                "direction": "maximize",
                "epoch": None,
                "global_step": None,
            },
            heading=f"Development metrics - equal-weight {mixed_name}",
        ),
        flush=True,
    )

    include_bilstm = mixed_score > base_score
    if include_bilstm:
        selected_members = with_bilstm
        selected_threshold = mixed_threshold
        selected_report = mixed_report
        selected_probabilities = mixed_probs
        selected_predicted = mixed_predicted
        selected_name = mixed_name
    else:
        selected_members = without_bilstm
        selected_threshold = base_threshold
        selected_report = base_report
        selected_probabilities = base_probs
        selected_predicted = base_predicted
        selected_name = base_name

    anger_index = list(ENGLISH_LABELS).index("anger")
    overlap = anger_error_overlap(
        targets,
        {
            **individual_predictions,
            f"ensemble_{base_name}": base_predicted,
            f"ensemble_{mixed_name}": mixed_predicted,
            "ensemble_selected": selected_predicted,
        },
        emotion_index=anger_index,
    )

    predictions = data.dev[["id"]].copy()
    for index, name in enumerate(ENGLISH_LABELS):
        predictions[name] = selected_predicted[:, index]
    predictions.to_csv(
        run_dir / "dev_predictions.csv", index=False, lineterminator="\n"
    )
    selected_probabilities.to_csv(
        run_dir / "dev_probabilities.csv", index=False, lineterminator="\n"
    )

    validation = {
        **selected_report,
        "schema_version": 1,
        "experiment": "english-ensemble",
        "split": "dev",
        "monitor": "macro_f1",
        "direction": "maximize",
        "threshold": selected_threshold,
        "members": list(selected_members),
        "ensemble_name": selected_name,
        "include_bilstm": include_bilstm,
    }
    _write_json(run_dir / "validation_report.json", validation)
    _write_json(
        run_dir / "metrics.json",
        {f"eval_{key}": value for key, value in selected_report["metrics"].items()},
    )
    _write_json(run_dir / "error_overlap_anger.json", overlap)
    comparison = {
        "schema_version": 1,
        "split": "dev",
        "label_names": list(ENGLISH_LABELS),
        "individuals": {
            name: {
                "macro_f1": individual_reports[name]["metrics"]["macro_f1"],
                "threshold": individual_thresholds[name],
                "metrics": individual_reports[name]["metrics"],
            }
            for name in individual_reports
        },
        "ensembles": {
            base_name: {
                "macro_f1": base_score,
                "threshold": base_threshold,
                "members": list(without_bilstm),
                "metrics": base_report["metrics"],
            },
            mixed_name: {
                "macro_f1": mixed_score,
                "threshold": mixed_threshold,
                "members": list(with_bilstm),
                "metrics": mixed_report["metrics"],
            },
        },
        "selected": {
            "name": selected_name,
            "members": list(selected_members),
            "macro_f1": selected_report["metrics"]["macro_f1"],
            "threshold": selected_threshold,
            "include_bilstm": include_bilstm,
            "selection_rule": selection_rule,
        },
    }
    _write_json(run_dir / "comparison.json", comparison)
    metadata = {
        "schema_version": 1,
        "experiment": "english-ensemble",
        "track": "a",
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "device": options.device,
        "release": options.release,
        "members": {
            member.name: {
                "kind": member.kind,
                "checkpoint": str(member.checkpoint),
                "probability_source": member_sources[member.name],
            }
            for member in members
        },
        "threshold_grid": list(options.threshold_grid),
        "selected": comparison["selected"],
        "data": {
            "validation_rows": len(data.dev),
            "validation_role": "dev",
            "provenance": data.metadata,
        },
        "artifacts": {
            "probabilities": "probabilities/",
            "dev_predictions": "dev_predictions.csv",
            "dev_probabilities": "dev_probabilities.csv",
            "validation_report": "validation_report.json",
            "comparison": "comparison.json",
            "error_overlap_anger": "error_overlap_anger.json",
        },
        "notes": [
            "Thresholds were selected on development data only",
            "Held-out test evaluation was not run by this command",
            *(
                []
                if options.xlm_roberta_checkpoint is not None
                else [
                    "XLM-RoBERTa omitted; ensemble is ModernBERT ± BiLSTM only",
                ]
            ),
        ],
    }
    _write_json(run_dir / "metadata.json", metadata)
    # Marker directory so evaluate tooling can recognize an exported config.
    config_dir = run_dir / "checkpoint"
    config_dir.mkdir()
    _write_json(
        config_dir / "metadata.json",
        {
            "schema_version": 1,
            "experiment": "english-ensemble",
            "track": "a",
            "model": "ensemble",
            "label_names": list(ENGLISH_LABELS),
            "threshold": selected_threshold,
            "members": list(selected_members),
            "ensemble_name": selected_name,
            "include_bilstm": include_bilstm,
        },
    )
    print(
        f"Selected ensemble: {selected_name}; threshold={selected_threshold:.2f}; "
        f"dev macro-F1={selected_report['metrics']['macro_f1']:.4f}; "
        f"include_bilstm={include_bilstm}",
        flush=True,
    )
    return run_dir


def evaluate_english_ensemble(
    run_dir,
    *,
    project_root=None,
    device="auto",
    release=None,
) -> dict:
    """Score the selected development ensemble once on prepared held-out test data."""
    from emotion_detection.datasets import load_prepared_reference_dataset
    from emotion_detection.evaluation.reference import (
        require_matching_test_fingerprint,
        write_heldout_artifacts,
    )

    root = Path(project_root or Path.cwd()).resolve()
    run = _resolve(Path(run_dir), root)
    metadata = _read_json(run / "metadata.json")
    if metadata.get("experiment") != "english-ensemble":
        raise ValueError("evaluate ensemble requires an english-ensemble run directory")
    if any(
        (run / name).exists()
        for name in ("test_metrics.json", "test_report.json", "test_predictions.csv")
    ):
        raise FileExistsError(
            "Final test artifacts already exist; refusing to overwrite or rescore"
        )
    selected = metadata.get("selected") or {}
    members = tuple(selected.get("members") or ())
    threshold = selected.get("threshold")
    if not members or threshold is None:
        raise ValueError("Ensemble run metadata is missing the selected configuration")

    prepared_release = release or metadata.get("release") or DEFAULT_RELEASE
    data = load_prepared_reference_dataset(
        "a", "eng", release=prepared_release, project_root=root
    )
    expected = (
        metadata.get("data", {})
        .get("provenance", {})
        .get("prepared_fingerprints", {})
        .get("test")
    )
    fingerprint = require_matching_test_fingerprint(data.test, expected)

    member_meta = metadata.get("members") or {}
    tables = {}
    for name in members:
        info = member_meta.get(name)
        if not info:
            raise ValueError(f"Ensemble metadata is missing member {name!r}")
        member = EnsembleMember(name, Path(info["checkpoint"]), info["kind"])
        model = _load_member_model(member, device=device)
        try:
            tables[name] = _probability_frame(model, data.test)
        finally:
            del model
        tables[name].to_csv(
            run / "probabilities" / f"{name}_test.csv",
            index=False,
            lineterminator="\n",
        )
    tables = align_probability_tables(tables)
    probabilities = average_probabilities(tables, members)
    predicted = decode_probabilities(probabilities, float(threshold))
    targets = BinaryEmotionTask().targets(data.test, ENGLISH_LABELS)
    report = multilabel_diagnostics(targets, predicted, ENGLISH_LABELS)
    report.update(
        {
            "schema_version": 1,
            "experiment": "english-ensemble",
            "status": "completed",
            "split": "test",
            "checkpoint": "checkpoint",
            "monitor": "macro_f1",
            "direction": "maximize",
            "selection_split": "dev",
            "track": "a",
            "threshold": float(threshold),
            "members": list(members),
            "ensemble_name": selected.get("name"),
            "rows": len(data.test),
            "data_fingerprint": fingerprint,
            "device": device,
        }
    )
    output = data.test[["id"]].copy()
    for index, name in enumerate(ENGLISH_LABELS):
        output[name] = predicted[:, index]
    return write_heldout_artifacts(run, report, output)
