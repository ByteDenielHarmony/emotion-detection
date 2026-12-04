"""Offline joint A+B ModernBERT tests use a tiny local checkpoint."""

import json
from pathlib import Path

import pandas as pd
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from emotion_detection.datasets.joint import (
    load_prepared_joint_dataset,
    validate_joint_frame,
)
from emotion_detection.datasets.reference_types import prepared_fingerprint
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.experiments.joint import (
    JointCompareOptions,
    JointTrainingOptions,
    compare_joint_separate,
    evaluate_joint_run,
    train_joint,
)
from emotion_detection.models.joint_modernbert import JointModernBert, joint_score


def tiny_joint_checkpoint(path: Path):
    vocabulary = {
        token: index
        for index, token in enumerate(
            ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "happy", "sad", "day", "text"]
        )
    }
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=32,
        model_input_names=["input_ids", "attention_mask"],
    )
    path.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(path)
    config = ModernBertConfig(
        vocab_size=len(vocabulary),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    ModernBertModel(config).save_pretrained(path)
    return path


def joint_frames():
    def frame(split, rows):
        records = []
        for index in range(rows):
            record = {
                "id": f"{split}-{index}",
                "id_b": f"{split}-b-{index}",
                "text": f"day text {split} {index}",
                "presence_intensity_consistent": True,
            }
            for offset, name in enumerate(ENGLISH_LABELS):
                present = int((index + offset) % 2 == 0)
                intensity = present * ((index + offset) % 3 + 1)
                record[f"{name}_present"] = present
                record[f"{name}_intensity"] = intensity
            records.append(record)
        return pd.DataFrame(records)

    splits = {
        "train": frame("train", 8),
        "dev": frame("dev", 4),
        "test": frame("test", 4),
    }
    for value in splits.values():
        validate_joint_frame(value)
    metadata = {
        "schema_version": 1,
        "experiment": "joint-ab",
        "preparation_variant": "joint-english-a-b-v1",
        "track": "joint",
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "prepared_fingerprints": {
            name: prepared_fingerprint(value) for name, value in splits.items()
        },
        "rows": {name: len(value) for name, value in splits.items()},
    }
    return splits, metadata


def _write_prepared_joint(root: Path, splits):
    processed = root / "data/processed"
    processed.mkdir(parents=True)
    for split, frame in splits.items():
        raw = pd.DataFrame(
            {
                "id_a": frame["id"],
                "id_b": frame["id_b"],
                "text": frame["text"],
                "presence_intensity_consistent": frame[
                    "presence_intensity_consistent"
                ],
            }
        )
        for name in ENGLISH_LABELS:
            raw[f"{name}_present"] = frame[f"{name}_present"]
            raw[f"{name}_intensity"] = frame[f"{name}_intensity"]
        raw.to_parquet(processed / f"{split}.parquet", index=False)


@pytest.fixture
def tiny_checkpoint(tmp_path):
    return tiny_joint_checkpoint(tmp_path / "modernbert-tiny")


def test_joint_score_is_equal_weight_mean():
    assert joint_score(0.8, 0.4) == pytest.approx(0.6)


def test_load_prepared_joint_dataset_is_read_only(tmp_path):
    splits, _ = joint_frames()
    _write_prepared_joint(tmp_path, splits)
    before = {
        split: (tmp_path / "data/processed" / f"{split}.parquet").read_bytes()
        for split in splits
    }
    data = load_prepared_joint_dataset(project_root=tmp_path)
    assert len(data.train) == 8
    assert data.label_names == ENGLISH_LABELS
    assert "anger_present" in data.train.columns
    assert "anger_intensity" in data.train.columns
    after = {
        split: (tmp_path / "data/processed" / f"{split}.parquet").read_bytes()
        for split in splits
    }
    assert before == after


def test_fit_selects_best_development_epoch_and_predicts(
    tmp_path, tiny_checkpoint, monkeypatch
):
    splits, metadata = joint_frames()
    monkeypatch.setattr(JointModernBert, "early_stopping_patience", 5)
    model = JointModernBert(
        model_name=str(tiny_checkpoint),
        revision=None,
        device="cpu",
        seed=0,
        local_files_only=True,
        max_length=16,
    )
    model.fit(
        splits["train"],
        splits["dev"],
        output_dir=tmp_path / "output/runs",
        run_id="joint-ab",
        seed=0,
        epochs=2,
        monitor="joint_score",
        data_metadata=metadata,
    )
    run = tmp_path / "output/runs/joint-ab"
    history = (run / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 2
    selected = json.loads((run / "validation_report.json").read_text(encoding="utf-8"))
    assert selected["split"] == "dev"
    assert selected["monitor"] == "joint_score"
    assert "joint_score" in selected["metrics"]
    assert "macro_f1" in selected["metrics"]
    assert "pearson" in selected["metrics"]
    assert (run / "checkpoint" / "model.pt").is_file()
    assert (run / "checkpoint" / "metadata.json").is_file()
    assert (run / "checkpoint" / "encoder").is_dir()
    assert (run / "checkpoint" / "tokenizer").is_dir()
    predicted = model.predict(splits["test"])
    assert predicted["id"].tolist() == splits["test"]["id"].tolist()
    for name in ENGLISH_LABELS:
        assert f"{name}_present" in predicted.columns
        assert f"{name}_intensity" in predicted.columns
        assert predicted[f"{name}_intensity"].isin([0, 1, 2, 3]).all()
    assert model.evaluation_loss is not None
    loaded = JointModernBert.load(run / "checkpoint", device="cpu")
    again = loaded.predict(splits["test"])
    assert again["id"].tolist() == predicted["id"].tolist()


def test_train_and_evaluate_joint_refuse_test_overwrite(
    tmp_path, tiny_checkpoint, monkeypatch
):
    splits, _ = joint_frames()
    _write_prepared_joint(tmp_path, splits)

    class TinyJoint(JointModernBert):
        def __init__(self, **kwargs):
            kwargs = {
                **kwargs,
                "model_name": str(tiny_checkpoint),
                "revision": None,
                "local_files_only": True,
                "max_length": 16,
                "device": "cpu",
            }
            super().__init__(**kwargs)

    monkeypatch.setattr(
        "emotion_detection.experiments.joint.JointModernBert", TinyJoint
    )
    monkeypatch.setattr(TinyJoint, "early_stopping_patience", 5)

    run = train_joint(
        JointTrainingOptions(
            project_root=tmp_path,
            device="cpu",
            epochs=1,
            seed=0,
            run_id="joint-ab-wire",
            skip_test=True,
            monitor="joint_score",
        )
    )
    assert (run / "checkpoint" / "model.pt").is_file()
    assert not (run / "test_metrics.json").exists()

    report = evaluate_joint_run(run, project_root=tmp_path, device="cpu")
    assert report["split"] == "test"
    assert "joint_score" in report["metrics"]
    assert (run / "test_predictions.csv").is_file()

    with pytest.raises(FileExistsError):
        evaluate_joint_run(run, project_root=tmp_path, device="cpu")


def test_presence_and_intensity_objectives_and_compare(
    tmp_path, tiny_checkpoint, monkeypatch
):
    splits, _ = joint_frames()
    _write_prepared_joint(tmp_path, splits)

    class TinyJoint(JointModernBert):
        def __init__(self, **kwargs):
            kwargs["model_name"] = str(tiny_checkpoint)
            kwargs["revision"] = None
            kwargs["local_files_only"] = True
            kwargs["max_length"] = 16
            kwargs["device"] = "cpu"
            super().__init__(**kwargs)

    monkeypatch.setattr(
        "emotion_detection.experiments.joint.JointModernBert", TinyJoint
    )
    monkeypatch.setattr(TinyJoint, "early_stopping_patience", 5)

    joint_run = train_joint(
        JointTrainingOptions(
            project_root=tmp_path,
            device="cpu",
            epochs=1,
            seed=0,
            run_id="joint-full",
            skip_test=True,
            objective="joint",
        )
    )
    presence_run = train_joint(
        JointTrainingOptions(
            project_root=tmp_path,
            device="cpu",
            epochs=1,
            seed=0,
            run_id="joint-presence",
            skip_test=True,
            objective="presence",
        )
    )
    intensity_run = train_joint(
        JointTrainingOptions(
            project_root=tmp_path,
            device="cpu",
            epochs=1,
            seed=0,
            run_id="joint-intensity",
            skip_test=True,
            objective="intensity",
        )
    )

    presence_meta = json.loads(
        (presence_run / "metadata.json").read_text(encoding="utf-8")
    )
    intensity_meta = json.loads(
        (intensity_run / "metadata.json").read_text(encoding="utf-8")
    )
    assert presence_meta["objective"] == "presence"
    assert presence_meta["training"]["monitor"] == "macro_f1"
    assert intensity_meta["objective"] == "intensity"
    assert intensity_meta["training"]["monitor"] == "pearson"

    presence_model = JointModernBert.load(presence_run / "checkpoint", device="cpu")
    presence_pred = presence_model.predict(splits["dev"])
    assert all(f"{name}_present" in presence_pred.columns for name in ENGLISH_LABELS)
    assert all(
        f"{name}_intensity" not in presence_pred.columns for name in ENGLISH_LABELS
    )

    intensity_model = JointModernBert.load(intensity_run / "checkpoint", device="cpu")
    intensity_pred = intensity_model.predict(splits["dev"])
    assert all(
        f"{name}_intensity" in intensity_pred.columns for name in ENGLISH_LABELS
    )
    assert all(
        f"{name}_present" not in intensity_pred.columns for name in ENGLISH_LABELS
    )

    compare = compare_joint_separate(
        JointCompareOptions(
            project_root=tmp_path,
            joint_run=joint_run,
            presence_run=presence_run,
            intensity_run=intensity_run,
            device="cpu",
            run_id="joint-compare-dev",
        )
    )
    report = json.loads((compare / "comparison.json").read_text(encoding="utf-8"))
    assert report["split"] == "dev"
    assert "joint_score" in report["metrics"]["joint"]
    assert "joint_score" in report["metrics"]["separate"]
    assert "delta_joint_minus_separate" in report["metrics"]
