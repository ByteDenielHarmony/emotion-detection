"""English A/B runner tests use a fake registered model and never download data."""

import json
import math
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import torch

from emotion_detection.cli import main
from emotion_detection.datasets.reference_types import (
    ReferenceDataset,
    prepared_fingerprint,
)
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.evaluation.development import DevelopmentLog
from emotion_detection.experiments.english import EnglishTrainingOptions, train_english
from emotion_detection.models.english import (
    register_english_model,
    unregister_english_model,
)


def _frame(track, split):
    columns = {
        "id": [f"{track}-{split}-1", f"{track}-{split}-2"],
        "text": ["Alpha", "Beta"],
    }
    for index, name in enumerate(ENGLISH_LABELS):
        if track == "a":
            columns[name] = [1, 0] if index % 2 == 0 else [0, 1]
        else:
            columns[name] = [0, 2] if index % 2 == 0 else [1, 3]
    return pd.DataFrame(columns)


def english_dataset(track):
    splits = {split: _frame(track, split) for split in ("train", "dev", "test")}
    metadata = {
        "track": track,
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "prepared_fingerprints": {
            split: prepared_fingerprint(frame) for split, frame in splits.items()
        },
    }
    return ReferenceDataset(
        train=splits["train"],
        dev=splits["dev"],
        test=splits["test"],
        label_names=ENGLISH_LABELS,
        metadata=metadata,
    )


class RecordingModel:
    """Writes real development artifacts, then predicts the gold test labels."""

    calls: ClassVar[list] = []
    fail_track = None
    bad_selection = False
    skip_checkpoint = False

    def __init__(self, options, dataset):
        self.options = options
        self.label_names = tuple(dataset.label_names)
        self.run_dir = None
        self.evaluation_loss = 0.25
        self.threshold = 0.5 if options.track == "a" else None

    def fit(
        self,
        train,
        dev,
        *,
        output_dir,
        run_id,
        seed,
        epochs,
        monitor,
        data_metadata,
    ):
        del seed, epochs, data_metadata
        type(self).calls.append(
            ("fit", self.options.track, list(train["id"]), list(dev["id"]), monitor)
        )
        if self.options.track == type(self).fail_track:
            raise RuntimeError("track failed")
        run_dir = output_dir / run_id
        run_dir.mkdir(parents=True)
        checkpoint = run_dir / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "model.json").write_text("{}\n", encoding="utf-8")
        log = DevelopmentLog(
            run_dir,
            track=self.options.track,
            label_names=self.label_names,
            monitor=monitor,
            threshold=self.threshold,
        )
        gold = dev[list(self.label_names)].to_numpy()
        log.record_epoch(
            epoch=1, targets=gold, predictions=np.zeros_like(gold), loss=0.9
        )
        log.record_epoch(epoch=2, targets=gold, predictions=gold, loss=0.1)
        log.select_best()
        if type(self).bad_selection:
            chosen = json.loads(
                (run_dir / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            (run_dir / "validation_report.json").write_text(
                json.dumps(chosen), encoding="utf-8"
            )
            (run_dir / "metrics.json").write_text(
                json.dumps({f"eval_{monitor}": chosen["metrics"][monitor]}),
                encoding="utf-8",
            )
        if type(self).skip_checkpoint:
            (checkpoint / "model.json").unlink()
            checkpoint.rmdir()
        self.run_dir = run_dir

    def predict(self, frame):
        type(self).calls.append(("predict", self.options.track, list(frame["id"])))
        predicted = frame[["id"]].copy()
        for name in self.label_names:
            predicted[name] = frame[name].to_numpy()
        return predicted


@pytest.fixture
def registered_model():
    RecordingModel.calls = []
    RecordingModel.fail_track = None
    RecordingModel.bad_selection = False
    RecordingModel.skip_checkpoint = False
    register_english_model("fake", RecordingModel)
    yield RecordingModel
    unregister_english_model("fake")


@pytest.fixture
def prepared(monkeypatch):
    def load(track, language="eng", **kwargs):
        del kwargs
        assert language == "eng"
        prepared.calls.append(("load", track))
        return english_dataset(track)

    def prepare(track, language, **kwargs):
        prepared.calls.append(("prepare", track, language, kwargs.get("interactive")))

    prepared.calls = []
    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", load
    )
    monkeypatch.setattr(
        "emotion_detection.datasets.prepare_reference_dataset", prepare
    )
    return prepared


def _options(tmp_path, **changes):
    values = {
        "model": "fake",
        "project_root": tmp_path,
        "track": "a",
        "device": "cpu",
        "run_id": "english-a",
        "seed": 7,
        "epochs": 3,
    }
    values.update(changes)
    return EnglishTrainingOptions(**values)


def test_registered_model_selects_on_development_and_scores_test_once(
    tmp_path, registered_model, prepared
):
    del registered_model
    run = train_english(_options(tmp_path))
    dataset = english_dataset("a")
    assert prepared.calls == [("load", "a")]
    assert RecordingModel.calls == [
        ("fit", "a", ["a-train-1", "a-train-2"], ["a-dev-1", "a-dev-2"], "macro_f1"),
        ("predict", "a", ["a-test-1", "a-test-2"]),
    ]
    history = (run / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 2
    selected = json.loads((run / "validation_report.json").read_text(encoding="utf-8"))
    assert selected["split"] == "dev"
    assert selected["epoch"] == 2
    assert selected["metrics"]["macro_f1"] == 1
    report = json.loads((run / "test_report.json").read_text(encoding="utf-8"))
    assert report["experiment"] == "english"
    assert report["selection_split"] == "dev"
    assert report["metrics"]["macro_f1"] == 1
    assert report["data_fingerprint"] == dataset.metadata["prepared_fingerprints"]["test"]
    saved = pd.read_csv(run / "test_predictions.csv", dtype=str)
    assert saved["id"].tolist() == dataset.test["id"].tolist()
    assert list(saved.columns) == ["id", *ENGLISH_LABELS]
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["seed"] == 7
    assert metadata["resources"]["device"] == "cpu"
    assert metadata["resources"]["inference_precision"] == "fp32"
    assert metadata["resources"]["fit_seconds"] >= 0
    assert metadata["resources"]["test_seconds"] >= 0
    assert metadata["resources"]["peak_vram_bytes"] is None
    assert metadata["data"]["provenance"]["prepared_fingerprints"]["test"] == (
        report["data_fingerprint"]
    )
    with pytest.raises(FileExistsError, match="already exists"):
        train_english(_options(tmp_path))
    assert prepared.calls == [("load", "a")]


def test_skip_test_writes_no_heldout_files(tmp_path, registered_model, prepared):
    del registered_model, prepared
    run = train_english(_options(tmp_path, run_id="dev-only", skip_test=True))
    assert [call[0] for call in RecordingModel.calls] == ["fit"]
    assert not list(run.glob("test_*"))
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["resources"]["test_seconds"] is None


def test_suite_runs_a_then_b_and_keeps_a_when_b_fails(
    tmp_path, registered_model, prepared
):
    del registered_model
    RecordingModel.fail_track = "b"
    with pytest.raises(RuntimeError, match="track failed"):
        train_english(_options(tmp_path, track="all", run_id="suite"))
    assert [call[:2] for call in RecordingModel.calls] == [
        ("fit", "a"),
        ("predict", "a"),
        ("fit", "b"),
    ]
    summary = json.loads((tmp_path / "output/runs/suite/summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["tracks"]["a"]["status"] == "completed"
    assert summary["tracks"]["a"]["development_score"] == 1
    assert summary["tracks"]["a"]["test_metrics"]["macro_f1"] == 1
    assert summary["tracks"]["b"]["status"] == "failed"
    assert (tmp_path / "output/runs/suite/a/test_predictions.csv").is_file()
    assert not (tmp_path / "output/runs/suite/b/test_metrics.json").exists()
    assert prepared.calls == [("load", "a"), ("load", "b")]


def test_prepare_runs_for_every_track_before_fit(tmp_path, registered_model, prepared):
    del registered_model
    train_english(
        _options(
            tmp_path,
            track="all",
            run_id="prepared-suite",
            prepare_data=True,
            non_interactive=True,
            skip_test=True,
        )
    )
    assert prepared.calls[:4] == [
        ("prepare", "a", "eng", False),
        ("prepare", "b", "eng", False),
        ("load", "a"),
        ("load", "b"),
    ]
    assert [call[0] for call in RecordingModel.calls] == ["fit", "fit"]


def test_unknown_model_and_cuda_stop_before_loading_data(tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        del args, kwargs
        raise AssertionError("data was touched")

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", explode
    )
    monkeypatch.setattr(
        "emotion_detection.datasets.prepare_reference_dataset", explode
    )
    with pytest.raises(ValueError, match="Unknown English experiment model"):
        train_english(_options(tmp_path, model="missing", prepare_data=True))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    register_english_model("fake", RecordingModel)
    try:
        with pytest.raises(ValueError, match="CUDA was requested"):
            train_english(
                _options(tmp_path, device="cuda", prepare_data=True, run_id="cuda-run")
            )
    finally:
        unregister_english_model("fake")


def test_weak_development_checkpoint_is_not_tested(
    tmp_path, registered_model, prepared
):
    del prepared
    registered_model.bad_selection = True
    with pytest.raises(ValueError, match="best development epoch"):
        train_english(_options(tmp_path, run_id="weak"))
    assert [call[0] for call in RecordingModel.calls] == ["fit"]
    run = tmp_path / "output/runs/weak"
    assert not list(run.glob("test_*"))


def test_missing_checkpoint_stops_before_the_test_set(
    tmp_path, registered_model, prepared
):
    del prepared
    registered_model.skip_checkpoint = True
    with pytest.raises(RuntimeError, match="exported checkpoint"):
        train_english(_options(tmp_path, run_id="empty"))
    assert [call[0] for call in RecordingModel.calls] == ["fit"]
    assert not list((tmp_path / "output/runs/empty").glob("test_*"))


def test_track_b_reports_pearson_on_the_same_prediction_contract(
    tmp_path, registered_model, prepared
):
    del registered_model, prepared
    run = train_english(_options(tmp_path, track="b", run_id="english-b"))
    report = json.loads((run / "test_report.json").read_text(encoding="utf-8"))
    assert report["monitor"] == "pearson"
    assert math.isclose(report["metrics"]["pearson"], 1)
    assert set(report["confusion_matrices"]) == set(ENGLISH_LABELS)
    assert len(report["confusion_matrices"]["anger"]) == 4
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["training"]["monitor"] == "pearson"
    assert metadata["training"]["best_epoch"] == 2


def test_development_log_keeps_the_later_tied_epoch_and_minimum_loss(tmp_path):
    labels = ("anger",)
    frame = np.array([[0], [1]])
    run = tmp_path / "tied"
    run.mkdir()
    log = DevelopmentLog(run, track="a", label_names=labels, monitor="macro_f1")
    log.record_epoch(epoch=1, targets=frame, predictions=frame, loss=0.4)
    log.record_epoch(epoch=2, targets=frame, predictions=frame, loss=0.4)
    chosen = log.select_best()
    assert chosen["epoch"] == 2
    assert len((run / "epoch_history.jsonl").read_text().splitlines()) == 2

    loss_run = tmp_path / "loss"
    loss_run.mkdir()
    loss_log = DevelopmentLog(loss_run, track="a", label_names=labels, monitor="loss")
    loss_log.record_epoch(epoch=1, targets=frame, predictions=frame, loss=0.2)
    loss_log.record_epoch(epoch=2, targets=frame, predictions=frame, loss=0.8)
    assert loss_log.select_best()["epoch"] == 1


def test_model_name_cannot_be_registered_twice():
    register_english_model("once", RecordingModel)
    try:
        with pytest.raises(ValueError, match="already registered"):
            register_english_model("once", RecordingModel)
    finally:
        unregister_english_model("once")


def test_cli_forwards_english_options_without_training(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake(options):
        seen["options"] = options
        return tmp_path / "run"

    monkeypatch.setattr("emotion_detection.experiments.english.train_english", fake)
    code = main(
        [
            "train",
            "english",
            "--model",
            "fake",
            "--track",
            "b",
            "--epochs",
            "3",
            "--seed",
            "7",
            "--run-id",
            "eng-b",
            "--device",
            "cpu",
            "--skip-test",
            "--prepare-data",
            "--non-interactive",
            "--project-root",
            str(tmp_path),
        ]
    )
    assert code == 0
    options = seen["options"]
    assert options.model == "fake"
    assert options.track == "b"
    assert options.epochs == 3
    assert options.seed == 7
    assert options.run_id == "eng-b"
    assert options.device == "cpu"
    assert options.skip_test is True
    assert options.prepare_data is True
    assert options.non_interactive is True
    assert "Final test evaluation skipped" in capsys.readouterr().out


def test_cli_rejects_track_c_before_the_handler():
    with pytest.raises(SystemExit) as error:
        main(["train", "english", "--model", "fake", "--track", "c"])
    assert error.value.code == 2
