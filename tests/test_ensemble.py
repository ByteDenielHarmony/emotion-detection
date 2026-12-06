"""Offline English Track A ensemble tests use synthetic probability tables."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from emotion_detection.cli import main
from emotion_detection.datasets.reference_types import prepared_fingerprint
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.experiments.ensemble import (
    EnglishEnsembleOptions,
    EnsembleMember,
    _ensemble_variants,
    _load_member_model,
    align_probability_tables,
    anger_error_overlap,
    average_probabilities,
    decode_probabilities,
    evaluate_english_ensemble,
    run_english_ensemble,
    select_threshold,
)


def _probs(ids, matrix):
    frame = pd.DataFrame({"id": ids})
    for index, name in enumerate(ENGLISH_LABELS):
        frame[name] = matrix[:, index]
    return frame


def test_align_probability_tables_requires_identical_ids_and_label_order():
    ids = ["a", "b"]
    left = _probs(ids, np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9, 0.1]]))
    right = left.copy()
    aligned = align_probability_tables({"left": left, "right": right})
    assert aligned["left"]["id"].tolist() == ids
    with pytest.raises(ValueError, match="not aligned"):
        align_probability_tables(
            {"left": left, "right": right.assign(id=["b", "a"])}
        )
    bad = left.rename(columns={"anger": "rage", "fear": "anger"})
    with pytest.raises(ValueError, match="id plus"):
        align_probability_tables({"left": left, "right": bad})


def test_average_and_threshold_selection_prefer_higher_macro_f1():
    ids = ["1", "2", "3", "4"]
    targets = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
        ],
        dtype=np.float32,
    )
    strong = _probs(
        ids,
        np.array(
            [
                [0.9, 0.1, 0.1, 0.1, 0.1],
                [0.1, 0.9, 0.1, 0.1, 0.1],
                [0.1, 0.1, 0.9, 0.1, 0.1],
                [0.1, 0.1, 0.1, 0.9, 0.1],
            ]
        ),
    )
    weak = _probs(
        ids,
        np.array(
            [
                [0.4, 0.6, 0.6, 0.6, 0.6],
                [0.6, 0.4, 0.6, 0.6, 0.6],
                [0.6, 0.6, 0.4, 0.6, 0.6],
                [0.6, 0.6, 0.6, 0.4, 0.6],
            ]
        ),
    )
    averaged = average_probabilities(
        {"strong": strong, "weak": weak}, ("strong", "weak")
    )
    assert averaged.loc[0, "anger"] == pytest.approx(0.65)
    threshold, report = select_threshold(
        averaged, targets, grid=(0.3, 0.5, 0.7)
    )
    assert threshold in {0.3, 0.5, 0.7}
    assert report["metrics"]["macro_f1"] >= 0.0
    predicted = decode_probabilities(averaged, threshold)
    assert predicted.shape == targets.shape


def test_ensemble_variants_support_modernbert_only_baseline():
    without, with_bilstm, rule = _ensemble_variants(("modernbert", "bilstm"))
    assert without == ("modernbert",)
    assert with_bilstm == ("modernbert", "bilstm")
    assert "ModernBERT" in rule
    without, with_bilstm, _ = _ensemble_variants(
        ("xlm-roberta", "modernbert", "bilstm")
    )
    assert without == ("xlm-roberta", "modernbert")
    assert with_bilstm == ("xlm-roberta", "modernbert", "bilstm")


def test_bilstm_kept_only_when_three_model_score_is_strictly_better():
    targets = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=np.float32)
    two = _probs(
        ["1", "2"],
        np.array([[0.9, 0.1, 0.1, 0.1, 0.1], [0.1, 0.9, 0.1, 0.1, 0.1]]),
    )
    three = _probs(
        ["1", "2"],
        np.array([[0.8, 0.2, 0.2, 0.2, 0.2], [0.2, 0.8, 0.2, 0.2, 0.2]]),
    )
    two_threshold, two_report = select_threshold(two, targets, grid=(0.5,))
    three_threshold, three_report = select_threshold(three, targets, grid=(0.5,))
    assert two_threshold == three_threshold == 0.5
    assert three_report["metrics"]["macro_f1"] <= two_report["metrics"]["macro_f1"]


def test_anger_error_overlap_counts_false_positives_and_negatives():
    targets = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    left = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    right = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ]
    )
    report = anger_error_overlap(
        targets, {"left": left, "right": right}, emotion_index=0
    )
    assert report["emotion"] == "anger"
    assert report["models"]["left"]["false_negatives"] == 1
    assert report["models"]["left"]["false_positives"] == 1
    assert report["models"]["right"]["false_negatives"] == 2
    assert report["models"]["right"]["false_positives"] == 2
    pair = report["pairwise"]["left__right"]
    assert pair["false_positive_overlap"] == 1
    assert pair["false_negative_overlap"] == 1


@pytest.fixture
def ensemble_inputs(tmp_path, monkeypatch):
    labels = np.tile([0, 1], (len(ENGLISH_LABELS), 1)).T
    dev = _probs(["001", "002"], labels).assign(text=["dev one", "dev two"])
    test = _probs(["003", "004"], labels).assign(text=["test one", "test two"])
    data = SimpleNamespace(
        label_names=ENGLISH_LABELS,
        dev=dev,
        test=test,
        metadata={
            "prepared_fingerprints": {
                "dev": prepared_fingerprint(dev),
                "test": prepared_fingerprint(test),
            }
        },
    )
    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset",
        lambda *args, **kwargs: data,
    )
    calls = []

    def load(member, *, device):
        def predict(frame):
            calls.append((member.kind, frame["id"].tolist()))
            if member.kind == "bilstm":
                values = np.full((len(frame), len(ENGLISH_LABELS)), 0.4)
                if frame["id"].iloc[0] == "003":
                    values = 0.6 + 0.3 * frame[list(ENGLISH_LABELS)].to_numpy()
            else:
                values = 0.1 + 0.8 * frame[list(ENGLISH_LABELS)].to_numpy()
            return _probs(frame["id"].tolist(), values.astype(np.float32))

        return SimpleNamespace(predict_proba=predict)

    monkeypatch.setattr(
        "emotion_detection.experiments.ensemble._load_member_model", load
    )
    paths = {
        "modernbert": tmp_path / "modernbert/checkpoint",
        "bilstm": tmp_path / "bilstm/checkpoint",
        "xlm-roberta": tmp_path / "xlm-r/checkpoint",
    }
    for kind, path in paths.items():
        path.mkdir(parents=True)
        metadata = {"track": "a", "label_names": ENGLISH_LABELS}
        if kind != "xlm-roberta":
            metadata.update(experiment="english", model=kind)
        (path / "metadata.json").write_text(json.dumps(metadata))
        if kind == "bilstm":
            (path / "model.pt").write_bytes(b"synthetic weights")
        else:
            (path / "config.json").write_text(json.dumps({"model_type": kind}))
            (path / "tokenizer_config.json").write_text("{}")
            (path / "tokenizer.json").write_text("{}")
            (path / "model.safetensors").write_bytes(b"synthetic weights")
    options = EnglishEnsembleOptions(
        project_root=tmp_path,
        modernbert_run=paths["modernbert"].parent,
        bilstm_run=paths["bilstm"].parent,
        xlm_roberta_checkpoint=paths["xlm-roberta"],
        device="cpu",
        run_id="first",
    )
    return options, paths, calls


def test_ensemble_reuses_verified_caches_and_scores_selected_members(ensemble_inputs):
    options, _, calls = ensemble_inputs
    original = run_english_ensemble(options)
    assert len(calls) == 3
    calls.clear()
    cached = run_english_ensemble(
        replace(options, run_id="cached", probabilities_dir=original / "probabilities")
    )
    assert calls == []
    assert (cached / "comparison.json").read_bytes() == (
        original / "comparison.json"
    ).read_bytes()
    report = evaluate_english_ensemble(
        cached, project_root=options.project_root, device="cpu"
    )
    assert report["members"] == ["xlm-roberta", "modernbert"]
    assert report["metrics"]["macro_f1"] == 1
    assert calls == [("xlm-roberta", ["003", "004"]), ("modernbert", ["003", "004"])]
    comparison = json.loads((cached / "test_comparison.json").read_text())
    assert set(comparison["ensembles"]) == {"xlm-roberta+modernbert"}
    with pytest.raises(FileExistsError, match="already exist"):
        evaluate_english_ensemble(
            cached, project_root=options.project_root, device="cpu"
        )


def test_ensemble_refuses_changed_checkpoint_and_mismatched_cache(ensemble_inputs):
    options, paths, calls = ensemble_inputs
    original = run_english_ensemble(options)
    calls.clear()
    (paths["xlm-roberta"] / "model.safetensors").write_bytes(b"different weights")
    with pytest.raises(ValueError, match="does not match the saved ensemble"):
        evaluate_english_ensemble(
            original, project_root=options.project_root, device="cpu"
        )
    with pytest.raises(ValueError, match="cache uses a different"):
        run_english_ensemble(
            replace(
                options, run_id="stale", probabilities_dir=original / "probabilities"
            )
        )
    assert calls == []
    assert not (original.parent / "stale").exists()


def test_ensemble_refuses_cache_csv_with_a_mismatched_sidecar(ensemble_inputs):
    options, _, calls = ensemble_inputs
    original = run_english_ensemble(options)
    cache_dir = original / "probabilities"
    cache = cache_dir / "xlm-roberta_dev.csv"
    probabilities = pd.read_csv(cache, dtype={"id": str})
    probabilities.loc[0, "anger"] = 0.4
    probabilities.to_csv(cache, index=False)
    calls.clear()
    with pytest.raises(ValueError, match="cache does not match"):
        run_english_ensemble(
            replace(options, run_id="tampered", probabilities_dir=cache_dir)
        )
    assert calls == []


def test_legacy_ensemble_revalidates_saved_development_probabilities(ensemble_inputs):
    options, _, calls = ensemble_inputs
    original = run_english_ensemble(options)
    metadata_path = original / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    del metadata["test_ready"]
    metadata["schema_version"] = 1
    for member in metadata["members"].values():
        del member["checkpoint_fingerprint"]
    metadata_path.write_text(json.dumps(metadata))
    calls.clear()
    report = evaluate_english_ensemble(
        original, project_root=options.project_root, device="cpu"
    )
    assert report["threshold"] == metadata["selected"]["threshold"]
    assert [ids for _, ids in calls] == [
        ["001", "002"],
        ["001", "002"],
        ["003", "004"],
        ["003", "004"],
    ]


def test_ensemble_cache_without_checkpoint_is_development_only(ensemble_inputs):
    options, paths, calls = ensemble_inputs
    original = run_english_ensemble(options)
    (paths["xlm-roberta"] / "model.safetensors").unlink()
    calls.clear()
    cached = run_english_ensemble(
        replace(
            options, run_id="dev-only", probabilities_dir=original / "probabilities"
        )
    )
    assert not json.loads((cached / "metadata.json").read_text())["test_ready"]
    with pytest.raises(ValueError, match="development-only"):
        evaluate_english_ensemble(
            cached, project_root=options.project_root, device="cpu"
        )
    assert calls == []


def test_ensemble_requires_xlm_roberta_in_xlm_slot(ensemble_inputs):
    options, paths, calls = ensemble_inputs
    with pytest.raises(ValueError, match="requires an XLM-RoBERTa checkpoint"):
        run_english_ensemble(
            replace(options, xlm_roberta_checkpoint=paths["modernbert"])
        )
    assert calls == []


@pytest.mark.parametrize("split", ["dev", "test"])
def test_cli_checkpoints_build_fixed_ensemble(ensemble_inputs, split):
    options, paths, calls = ensemble_inputs
    metadata_path = paths["modernbert"] / "metadata.json"
    metadata_path.write_text(json.dumps({"track": "a", "label_names": ENGLISH_LABELS}))
    root = options.project_root
    run = root / "output/runs/fixed"
    args = [
        "ensemble",
        "english",
        "--project-root",
        str(root),
        "--xlm-roberta-checkpoint",
        str(paths["xlm-roberta"]),
        "--modernbert-checkpoint",
        str(paths["modernbert"]),
        "--bilstm-checkpoint",
        str(paths["bilstm"]),
        "--split",
        split,
        "--device",
        "cpu",
        "--run-id",
        run.name,
    ]
    assert main(args) == 0

    kinds = ["xlm-roberta", "modernbert", "bilstm"]
    comparison = json.loads((run / "comparison.json").read_text())
    assert comparison["selected"]["members"] == kinds
    assert comparison["ensembles"]["xlm-roberta+modernbert"]["macro_f1"] == 1
    expected_dev = [(kind, ["001", "002"]) for kind in kinds]
    expected_test = [(kind, ["003", "004"]) for kind in kinds]
    if split == "dev":
        assert calls == expected_dev
        assert not (run / "test_report.json").exists()
        assert not (run / "test_comparison.json").exists()
        calls.clear()
        args = [
            "evaluate",
            "ensemble",
            "--project-root",
            str(root),
            "--run-dir",
            str(run),
            "--device",
            "cpu",
        ]
        assert main(args) == 0
        assert calls == expected_test
    else:
        assert calls == expected_dev + expected_test

    report = json.loads((run / "test_report.json").read_text())
    assert report["members"] == kinds
    assert report["threshold"] == comparison["selected"]["threshold"]
    bilstm = report["individuals"]["bilstm"]
    assert bilstm["threshold"] == comparison["individuals"]["bilstm"]["threshold"]
    assert bilstm["metrics"]["macro_f1"] == pytest.approx(2 / 3)

    test_comparison = json.loads((run / "test_comparison.json").read_text())
    assert test_comparison["selection_split"] == "dev"
    assert test_comparison["data_fingerprint"] == report["data_fingerprint"]
    pair, trio = "xlm-roberta+modernbert", "xlm-roberta+modernbert+bilstm"
    assert test_comparison["selected"] == trio
    test_variants = test_comparison["ensembles"]
    assert set(test_variants) == {pair, trio}
    for name in (pair, trio):
        dev_threshold = comparison["ensembles"][name]["threshold"]
        assert test_variants[name]["threshold"] == dev_threshold
    assert test_variants[pair]["macro_f1"] == 1
    assert test_variants[trio]["metrics"] == report["metrics"]
    assert test_variants[trio]["macro_f1"] < test_variants[pair]["macro_f1"]

    tables = [
        pd.read_csv(run / "probabilities" / f"{kind}_test.csv", dtype={"id": str})
        for kind in kinds
    ]
    saved = pd.read_csv(run / "test_probabilities.csv", dtype={"id": str})
    assert saved["id"].tolist() == ["003", "004"]
    np.testing.assert_allclose(
        saved[list(ENGLISH_LABELS)],
        np.mean([table[list(ENGLISH_LABELS)] for table in tables], axis=0),
    )


def test_direct_checkpoints_require_all_three(ensemble_inputs):
    options, paths, calls = ensemble_inputs
    with pytest.raises(ValueError, match="all three checkpoint flags"):
        run_english_ensemble(
            replace(
                options, modernbert_run=None, modernbert_checkpoint=paths["modernbert"]
            )
        )
    assert calls == []


def test_reference_modernbert_dispatches_to_reference_loader(tmp_path, monkeypatch):
    (tmp_path / "metadata.json").write_text(json.dumps({"track": "a"}))
    model = object()

    def load(checkpoint, *, device):
        assert checkpoint == tmp_path
        assert device == "cpu"
        return model

    monkeypatch.setattr(
        "emotion_detection.reference_baselines.load_reference_model", load
    )
    member = EnsembleMember("modernbert", tmp_path, "modernbert")
    assert _load_member_model(member, device="cpu") is model


def test_ensemble_rejects_mismatched_checkpoint_split(ensemble_inputs):
    options, paths, calls = ensemble_inputs
    path = paths["xlm-roberta"] / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["data"] = {"provenance": {"prepared_fingerprints": {"dev": "different"}}}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different dev split"):
        run_english_ensemble(options)
    assert calls == []
