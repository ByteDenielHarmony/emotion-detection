"""English Track A probability ensembles with development-only threshold selection.

Member sigmoid probabilities are regenerated from exported checkpoints (or loaded
from cached probability tables). Hard label CSVs alone are not used as soft scores.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from emotion_detection.datasets.reference_types import prepared_fingerprint
from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS
from emotion_detection.evaluation.metrics import multilabel_diagnostics
from emotion_detection.evaluation.reporting import format_classification_report
from emotion_detection.models.english import load_english_checkpoint
from emotion_detection.reference_baselines.tasks import BinaryEmotionTask

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_THRESHOLD_GRID = tuple(round(value, 2) for value in np.arange(0.05, 1.0, 0.05))
_TEST_COMPARISON = "test_comparison.json"


@dataclass(frozen=True)
class EnsembleMember:
    name: str
    checkpoint: Path
    kind: str  # xlm-roberta | modernbert | bilstm


@dataclass(frozen=True)
class EnglishEnsembleOptions:
    project_root: Path
    modernbert_run: Path | None = None
    bilstm_run: Path | None = None
    xlm_roberta_checkpoint: Path | None = None
    device: str = "auto"
    release: str = DEFAULT_RELEASE
    run_id: str | None = None
    threshold_grid: tuple[float, ...] = _THRESHOLD_GRID
    probabilities_dir: Path | None = None
    modernbert_checkpoint: Path | None = None
    bilstm_checkpoint: Path | None = None
    split: str = "dev"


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


def _file_fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checkpoint_fingerprint(
    member: EnsembleMember, *, data_fingerprints: dict
) -> str | None:
    """Validate a member against the evaluation splits and hash its local export."""
    checkpoint = member.checkpoint
    metadata_path = checkpoint / "metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = _read_json(metadata_path)
    if (
        metadata.get("track") != "a"
        or tuple(metadata.get("label_names", ())) != ENGLISH_LABELS
    ):
        raise ValueError(f"{member.name} requires an English Track A checkpoint")
    if member.kind != "bilstm":
        config_path = checkpoint / "config.json"
        if not config_path.is_file():
            return None
        model_type = _read_json(config_path).get("model_type")
        xlm_roberta_types = {"xlm-roberta", "xlm-roberta-xl"}
        if member.kind == "xlm-roberta" and model_type not in xlm_roberta_types:
            raise ValueError(
                "The XLM-RoBERTa member requires an XLM-RoBERTa checkpoint"
            )
        if member.kind == "modernbert" and (
            model_type != "modernbert"
            or (
                metadata.get("experiment") is not None
                and (metadata.get("experiment"), metadata.get("model"))
                != ("english", "modernbert")
            )
        ):
            raise ValueError("Expected an English Track A ModernBERT checkpoint")
    elif (metadata.get("experiment"), metadata.get("model")) != ("english", "bilstm"):
        raise ValueError("Expected an English bilstm checkpoint")

    recorded_fingerprints = (
        metadata.get("data", {}).get("provenance", {}).get("prepared_fingerprints", {})
    )
    for split in ("dev", "test"):
        if (
            split in recorded_fingerprints
            and split in data_fingerprints
            and recorded_fingerprints[split] != data_fingerprints[split]
        ):
            raise ValueError(
                f"{member.name} checkpoint was prepared against a different {split} split"
            )

    if member.kind == "bilstm":
        if not (checkpoint / "model.pt").is_file():
            return None
    else:
        required = ("config.json", "tokenizer_config.json")
        if not all((checkpoint / name).is_file() for name in required):
            return None
        tokenizers = ("tokenizer.json", "sentencepiece.bpe.model", "tokenizer.model")
        if not any((checkpoint / name).is_file() for name in tokenizers):
            return None
        for name in ("model.safetensors", "pytorch_model.bin"):
            index = checkpoint / f"{name}.index.json"
            if (checkpoint / name).is_file():
                break
            if index.is_file():
                shards = _read_json(index).get("weight_map", {}).values()
                if shards and all((checkpoint / shard).is_file() for shard in shards):
                    break
        else:
            return None

    files = sorted(
        (path.relative_to(checkpoint).as_posix(), _file_fingerprint(path))
        for path in checkpoint.rglob("*")
        if path.is_file()
    )
    return hashlib.sha256(json.dumps(files).encode("utf-8")).hexdigest()


def _load_member_model(member: EnsembleMember, *, device: str):
    is_reference = member.kind == "xlm-roberta" or (
        member.kind == "modernbert"
        and _read_json(member.checkpoint / "metadata.json").get("experiment") is None
    )
    if is_reference:
        from emotion_detection.reference_baselines import load_reference_model

        return load_reference_model(member.checkpoint, device=device)
    return load_english_checkpoint(member.kind, member.checkpoint, device=device)


def _validate_probability_frame(
    predicted: pd.DataFrame, *, reference_ids: list | None = None
) -> pd.DataFrame:
    if list(predicted.columns)[:1] != ["id"]:
        raise ValueError("Probability frame must start with an id column")
    names = list(ENGLISH_LABELS)
    missing = [name for name in names if name not in predicted.columns]
    if missing:
        raise ValueError("Probability frame missing emotions: " + ", ".join(missing))
    ordered = predicted[["id", *names]].astype(dict.fromkeys(names, "float64"))
    if reference_ids is not None and ordered["id"].tolist() != reference_ids:
        raise ValueError("Probability predictions do not preserve input IDs/order")
    values = ordered[names].to_numpy()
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
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return _validate_probability_frame(table, reference_ids=reference_ids)


def _read_probability_cache(
    path, member, frame, dev_fingerprint, checkpoint_fingerprint
):
    """Load a cache and verify its provenance when the sidecar is available."""
    manifest_path = path.with_suffix(".json")
    verified = None
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if (
            manifest.get("schema_version") != 1
            or manifest.get("member") != member.name
            or manifest.get("dev_fingerprint") != dev_fingerprint
            or manifest.get("csv_fingerprint") != _file_fingerprint(path)
        ):
            raise ValueError(
                f"Probability cache does not match {member.name} development data: {path}"
            )
        cached_checkpoint = manifest.get("checkpoint_fingerprint")
        if cached_checkpoint and checkpoint_fingerprint:
            if cached_checkpoint != checkpoint_fingerprint:
                raise ValueError(
                    f"Probability cache uses a different {member.name} checkpoint: {path}"
                )
            verified = checkpoint_fingerprint
    return _load_probability_csv(path, reference_ids=frame["id"].tolist()), verified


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
    if (
        options.modernbert_checkpoint is not None
        or options.bilstm_checkpoint is not None
    ):
        if (
            options.xlm_roberta_checkpoint is None
            or options.modernbert_checkpoint is None
            or options.bilstm_checkpoint is None
            or options.modernbert_run is not None
            or options.bilstm_run is not None
        ):
            raise ValueError(
                "Specify all three checkpoint flags together: --xlm-roberta-checkpoint, "
                "--modernbert-checkpoint, and --bilstm-checkpoint"
            )
        modernbert_checkpoint = _resolve(options.modernbert_checkpoint, root)
        bilstm_checkpoint = _resolve(options.bilstm_checkpoint, root)
    else:
        if options.modernbert_run is None or options.bilstm_run is None:
            raise ValueError("Specify --modernbert-run and --bilstm-run")
        modernbert_checkpoint = _resolve(options.modernbert_run, root) / "checkpoint"
        bilstm_checkpoint = _resolve(options.bilstm_run, root) / "checkpoint"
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
            EnsembleMember("modernbert", modernbert_checkpoint, "modernbert"),
            EnsembleMember("bilstm", bilstm_checkpoint, "bilstm"),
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
    """Select on development data and optionally score the frozen ensemble on test."""
    if options.split not in {"dev", "test"}:
        raise ValueError("Ensemble split must be dev or test")
    run_dir = _select_english_ensemble(options)
    if options.split == "test":
        evaluate_english_ensemble(
            run_dir, project_root=options.project_root, device=options.device
        )
    return run_dir


def _select_english_ensemble(options: EnglishEnsembleOptions) -> Path:
    """Fit thresholds on development probabilities and save the selected setup."""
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
    dev_fingerprint = prepared_fingerprint(data.dev)
    data_fingerprints = data.metadata.get("prepared_fingerprints", {})
    targets = BinaryEmotionTask().targets(data.dev, ENGLISH_LABELS)
    tables = {}
    member_sources = {}
    individual_reports = {}
    individual_predictions = {}
    individual_thresholds = {}
    for member in members:
        checkpoint_fingerprint = _checkpoint_fingerprint(
            member, data_fingerprints=data_fingerprints
        )
        cached = None if cached_dir is None else cached_dir / f"{member.name}_dev.csv"
        if cached is not None and cached.is_file():
            probabilities, verified = _read_probability_cache(
                cached, member, data.dev, dev_fingerprint, checkpoint_fingerprint
            )
            probability_source = f"cached:{cached}"
        else:
            if checkpoint_fingerprint is None:
                raise FileNotFoundError(
                    f"Missing or incomplete {member.name} checkpoint: {member.checkpoint}. "
                    "Supply the exported checkpoint or a development cache via "
                    f"--probabilities-dir with {member.name}_dev.csv."
                )
            model = _load_member_model(member, device=options.device)
            try:
                probabilities = _probability_frame(model, data.dev)
            finally:
                del model
            verified = checkpoint_fingerprint
            probability_source = f"checkpoint:{member.checkpoint}"
        member_sources[member.name] = {
            "kind": member.kind,
            "checkpoint": str(member.checkpoint),
            "probability_source": probability_source,
            "checkpoint_fingerprint": verified,
        }
        tables[member.name] = probabilities
        threshold, report = select_threshold(
            probabilities, targets, grid=options.threshold_grid
        )
        member_sources[member.name]["threshold"] = threshold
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

    fixed_members = options.modernbert_checkpoint is not None
    if fixed_members:
        selection_rule = "use all three specified checkpoints with equal weights"
    include_bilstm = fixed_members or mixed_score > base_score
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

    run_dir.mkdir(parents=True, exist_ok=False)
    probability_dir = run_dir / "probabilities"
    probability_dir.mkdir()
    for name, probabilities in tables.items():
        path = probability_dir / f"{name}_dev.csv"
        probabilities.to_csv(path, index=False, lineterminator="\n")
        checkpoint_fingerprint = member_sources[name]["checkpoint_fingerprint"]
        _write_json(
            path.with_suffix(".json"),
            {
                "schema_version": 1,
                "member": name,
                "dev_fingerprint": dev_fingerprint,
                "csv_fingerprint": _file_fingerprint(path),
                "checkpoint_fingerprint": checkpoint_fingerprint,
            },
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
    test_ready = all(
        member_sources[name]["checkpoint_fingerprint"] for name in selected_members
    )
    metadata = {
        "schema_version": 2,
        "experiment": "english-ensemble",
        "track": "a",
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "device": options.device,
        "release": options.release,
        "members": member_sources,
        "test_ready": test_ready,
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
    if not test_ready:
        print(
            "Development-only ensemble: selected members need verified checkpoint "
            "provenance for held-out evaluation.",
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
    from emotion_detection.evaluation.reference import reserve_heldout_evaluation

    root = Path(project_root or Path.cwd()).resolve()
    run = _resolve(Path(run_dir), root)
    with reserve_heldout_evaluation(run):
        return _evaluate_ensemble_test(run, root, device=device, release=release)


def _test_ensemble_comparison(
    variants: dict,
    selected_report: dict,
    tables: dict[str, pd.DataFrame],
    targets: np.ndarray,
) -> dict:
    """Score only development variants covered by the available member probabilities."""
    selected_name = selected_report["ensemble_name"]
    selected_metrics = selected_report["metrics"]
    ensembles = {
        selected_name: {
            "members": selected_report["members"],
            "threshold": selected_report["threshold"],
            "macro_f1": selected_metrics["macro_f1"],
            "metrics": selected_metrics,
        }
    }
    for name, variant in variants.items():
        members = tuple(variant["members"])
        if name == selected_name or not set(members).issubset(tables):
            continue
        threshold = float(variant["threshold"])
        probabilities = average_probabilities(tables, members)
        predicted = decode_probabilities(probabilities, threshold)
        metrics = multilabel_diagnostics(targets, predicted, ENGLISH_LABELS)["metrics"]
        ensembles[name] = {
            "members": list(members),
            "threshold": threshold,
            "macro_f1": metrics["macro_f1"],
            "metrics": metrics,
        }
    return {
        "schema_version": 1,
        "split": "test",
        "selection_split": "dev",
        "label_names": list(ENGLISH_LABELS),
        "rows": selected_report["rows"],
        "data_fingerprint": selected_report["data_fingerprint"],
        "selected": selected_name,
        "ensembles": ensembles,
    }


def _evaluate_ensemble_test(run, root, *, device, release):
    from emotion_detection.datasets import load_prepared_reference_dataset
    from emotion_detection.evaluation.reference import (
        require_matching_test_fingerprint,
        write_heldout_artifacts,
    )
    from emotion_detection.reference_baselines.transformer import resolve_device

    metadata = _read_json(run / "metadata.json")
    if metadata.get("experiment") != "english-ensemble":
        raise ValueError("evaluate ensemble requires an english-ensemble run directory")
    if metadata.get("test_ready") is False:
        raise ValueError(
            "This ensemble is development-only; rerun ensemble selection with "
            "verified checkpoints or matching development cache sidecars"
        )
    selected = metadata.get("selected") or {}
    members = tuple(selected.get("members") or ())
    threshold = selected.get("threshold")
    if not members or threshold is None:
        raise ValueError("Ensemble run metadata is missing the selected configuration")
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if any(name not in {"xlm-roberta", "modernbert", "bilstm"} for name in members):
        raise ValueError("Ensemble run has an unsupported selected member")
    device = resolve_device(device)

    prepared_release = release or metadata.get("release") or DEFAULT_RELEASE
    data = load_prepared_reference_dataset(
        "a", "eng", release=prepared_release, project_root=root
    )
    provenance = metadata.get("data", {}).get("provenance", {})
    fingerprints = provenance.get("prepared_fingerprints", {})
    fingerprint = require_matching_test_fingerprint(data.test, fingerprints.get("test"))
    if prepared_fingerprint(data.dev) != fingerprints.get("dev"):
        raise ValueError("Prepared development data does not match the saved ensemble")

    # Preflight every selected member before running any held-out inference.
    specs = []
    legacy_members = []
    member_thresholds = {}
    test_paths = {name: f"probabilities/{name}_test.csv" for name in members}
    for path in (_TEST_COMPARISON, "test_probabilities.csv", *test_paths.values()):
        if (run / path).exists():
            raise FileExistsError(f"Final test artifact already exists: {path}")
    comparison_path = run / "comparison.json"
    variants = (
        _read_json(comparison_path)["ensembles"] if comparison_path.is_file() else {}
    )
    for name in members:
        info = metadata.get("members", {}).get(name)
        if not info or info.get("kind") != name:
            raise ValueError(f"Ensemble metadata is missing member {name!r}")
        member = EnsembleMember(name, Path(info["checkpoint"]), info["kind"])
        current = _checkpoint_fingerprint(member, data_fingerprints=fingerprints)
        if current is None:
            raise FileNotFoundError(
                f"Missing or incomplete selected checkpoint: {member.checkpoint}"
            )
        if metadata.get("schema_version") == 1:
            legacy_members.append(member)
        elif current != info.get("checkpoint_fingerprint"):
            raise ValueError(
                f"{name} checkpoint does not match the saved ensemble selection"
            )
        specs.append(member)
        if "threshold" in info:
            member_thresholds[name] = info["threshold"]

    # Legacy runs did not record weight hashes. Verify their saved development
    # probabilities against the current checkpoints without retuning thresholds.
    for member in legacy_members:
        model = _load_member_model(member, device=device)
        try:
            current_dev = _probability_frame(model, data.dev)
        finally:
            del model
        saved_dev = _load_probability_csv(
            run / "probabilities" / f"{member.name}_dev.csv",
            reference_ids=data.dev["id"].tolist(),
        )
        if not np.allclose(
            current_dev[list(ENGLISH_LABELS)],
            saved_dev[list(ENGLISH_LABELS)],
            atol=1e-6,
            rtol=1e-5,
        ):
            raise ValueError(
                f"Legacy ensemble probabilities do not match {member.name}; "
                "rerun development ensemble selection"
            )

    tables = {}
    for member in specs:
        model = _load_member_model(member, device=device)
        try:
            tables[member.name] = _probability_frame(model, data.test)
        finally:
            del model
    tables = align_probability_tables(tables)
    probabilities = average_probabilities(tables, members)
    predicted = decode_probabilities(probabilities, threshold)
    targets = BinaryEmotionTask().targets(data.test, ENGLISH_LABELS)
    report = multilabel_diagnostics(targets, predicted, ENGLISH_LABELS)
    individuals = {
        name: {
            "threshold": member_threshold,
            "metrics": multilabel_diagnostics(
                targets,
                decode_probabilities(tables[name], member_threshold),
                ENGLISH_LABELS,
            )["metrics"],
        }
        for name, member_threshold in member_thresholds.items()
    }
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
            "threshold": threshold,
            "members": list(members),
            "ensemble_name": selected.get("name") or _variant_name(members),
            "individuals": individuals,
            "rows": len(data.test),
            "data_fingerprint": fingerprint,
            "device": device,
        }
    )
    output = data.test[["id"]].copy()
    for index, name in enumerate(ENGLISH_LABELS):
        output[name] = predicted[:, index]
    comparison = _test_ensemble_comparison(variants, report, tables, targets)
    return write_heldout_artifacts(
        run,
        report,
        output,
        extra_reports={_TEST_COMPARISON: comparison},
        extra_predictions={
            "test_probabilities.csv": probabilities,
            **{test_paths[name]: tables[name] for name in members},
        },
    )
