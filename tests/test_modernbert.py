"""Offline ModernBERT Track A tests use a tiny local checkpoint."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    ModernBertConfig,
    ModernBertForMaskedLM,
    ModernBertForSequenceClassification,
    PreTrainedTokenizerFast,
)

from emotion_detection.cli import main
from emotion_detection.datasets.reference_types import (
    ReferenceDataset,
    prepared_fingerprint,
)
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.experiments.english import (
    EnglishTrainingOptions,
    evaluate_english_run,
    train_english,
)
from emotion_detection.models.english import (
    available_english_models,
    unregister_english_model,
)
from emotion_detection.models.joint_modernbert import JointModernBert
from emotion_detection.models.modernbert import (
    ModernBertTrackA,
    ensure_modernbert_registered,
)
from emotion_detection.reference_baselines.tasks import BinaryEmotionTask
from emotion_detection.reference_baselines.track_a import TrackAClassifier


def tiny_modernbert_checkpoint(path: Path, *, legacy_classifier=False):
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
        padding_side="left",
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
        cls_token_id=2,
        sep_token_id=3,
        num_labels=len(ENGLISH_LABELS),
        problem_type="multi_label_classification",
        classifier_pooling="mean",
        classifier_activation="gelu",
        classifier_bias=False,
        classifier_dropout=0.0,
    )
    model_class = (
        ModernBertForSequenceClassification
        if legacy_classifier
        else ModernBertForMaskedLM
    )
    model_class(config).save_pretrained(path)
    return path


def english_frames():
    def frame(split, rows):
        records = []
        for index in range(rows):
            labels = {
                name: int((index + offset) % 2 == 0)
                for offset, name in enumerate(ENGLISH_LABELS)
            }
            records.append(
                {
                    "id": f"{split}-{index}",
                    "text": f"day text {split} {index}",
                    **labels,
                }
            )
        return pd.DataFrame(records)

    splits = {
        "train": frame("train", 8),
        "dev": frame("dev", 4),
        "test": frame("test", 4),
    }
    metadata = {
        "track": "a",
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "prepared_fingerprints": {
            name: prepared_fingerprint(value) for name, value in splits.items()
        },
    }
    return ReferenceDataset(
        train=splits["train"],
        dev=splits["dev"],
        test=splits["test"],
        label_names=ENGLISH_LABELS,
        metadata=metadata,
    )


@pytest.fixture
def tiny_checkpoint(tmp_path):
    return tiny_modernbert_checkpoint(tmp_path / "modernbert-tiny")


def test_ensure_registered_is_idempotent_and_track_a_only():
    unregister_english_model("modernbert")
    ensure_modernbert_registered()
    ensure_modernbert_registered()
    assert "modernbert" in available_english_models()
    from emotion_detection.models.english import supported_english_tracks

    assert supported_english_tracks("modernbert") == ("a",)


@pytest.mark.parametrize("model_class", [ModernBertTrackA, JointModernBert])
def test_modernbert_defaults_to_pinned_large_without_changing_base_pin(model_class):
    classifier = model_class()
    assert classifier.model_name == "answerdotai/ModernBERT-large"
    assert classifier.revision == "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13"
    base = model_class(model_name="answerdotai/ModernBERT-base")
    assert base.revision == "8949b909ec900327062f0ebf497f51aef5e6f0c8"


def test_reference_track_a_uses_first_token_tanh_head_for_pretrained_modernbert(
    tiny_checkpoint,
):
    classifier = TrackAClassifier(model_name=str(tiny_checkpoint), local_files_only=True)
    model, tokenizer, _ = classifier._load_checkpoint(ENGLISH_LABELS)
    assert model.config.classifier_pooling == "cls"
    assert model.head.dense.bias is not None
    assert model.drop.p == 0.1
    batch = tokenizer(["happy", "happy day"], padding=True, return_tensors="pt")
    assert batch.input_ids[:, 0].tolist() == [tokenizer.cls_token_id] * 2
    assert batch.attention_mask[0, -1].item() == 0
    with torch.inference_mode():
        cls = model.model(**batch).last_hidden_state[:, 0, :]
        expected = model.classifier(model.head.norm(torch.tanh(model.head.dense(cls))))
        torch.testing.assert_close(model(**batch).logits, expected)


def test_reference_track_a_keeps_head_of_saved_modernbert_classifier(tmp_path):
    path = tiny_modernbert_checkpoint(tmp_path / "legacy", legacy_classifier=True)
    classifier = TrackAClassifier(model_name=str(path), local_files_only=True)
    model, tokenizer, _ = classifier._load_checkpoint(ENGLISH_LABELS)
    assert model.config.classifier_pooling == "mean"
    assert model.config.classifier_activation == "gelu"
    assert model.head.dense.bias is None
    assert model.drop.p == 0.0
    assert tokenizer.padding_side == "left"


def test_fit_selects_best_development_epoch_and_predicts(
    tmp_path, tiny_checkpoint, monkeypatch
):
    data = english_frames()
    monkeypatch.setattr(ModernBertTrackA, "early_stopping_patience", 6)
    # First three epochs tie for best; two later saves must retain epoch three.
    decoded_value = iter((1, 1, 1, 0, 0, 1))

    def decode(self, logits, num_labels, threshold):
        return np.full((len(logits), num_labels), next(decoded_value))

    monkeypatch.setattr(BinaryEmotionTask, "decode", decode)
    model = ModernBertTrackA(
        model_name=str(tiny_checkpoint),
        revision=None,
        device="cpu",
        seed=0,
        local_files_only=True,
        max_length=16,
        mixed_precision="no",
    )
    model.fit(
        data.train,
        data.dev,
        output_dir=tmp_path / "output/runs",
        run_id="modernbert-a",
        seed=0,
        epochs=5,
        monitor="macro_f1",
        data_metadata=data.metadata,
    )
    run = tmp_path / "output/runs/modernbert-a"
    history = (run / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 5
    selected = json.loads((run / "validation_report.json").read_text(encoding="utf-8"))
    assert selected["split"] == "dev"
    assert selected["monitor"] == "macro_f1"
    assert selected["epoch"] == 3
    training = run / "training"
    checkpoints = list(training.glob("checkpoint-*"))
    assert len(checkpoints) == 2
    assert all((checkpoint / "optimizer.pt").is_file() for checkpoint in checkpoints)
    assert (run / "checkpoint" / "config.json").is_file()
    assert (run / "checkpoint" / "metadata.json").is_file()
    predicted = model.predict(data.test)
    assert predicted["id"].tolist() == data.test["id"].tolist()
    assert list(predicted.columns) == ["id", *ENGLISH_LABELS]
    assert model.evaluation_loss is not None
    assert model.inference_precision == "fp32"
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["model"] == "modernbert"
    assert metadata["training"]["monitor"] == "macro_f1"
    assert Path(metadata["training"]["best_checkpoint"]).is_dir()
    assert metadata["capacity_note"]
    restored = ModernBertTrackA.load(run / "checkpoint", device="cpu")
    assert restored.model.config.classifier_pooling == "cls"
    assert restored.model.config.classifier_activation == "tanh"
    assert restored.tokenizer.padding_side == "right"
    pd.testing.assert_frame_equal(
        restored.predict_proba(data.test), model.predict_proba(data.test)
    )


def test_train_english_wires_modernbert_with_local_weights(
    tmp_path, tiny_checkpoint, monkeypatch
):
    from emotion_detection.models import modernbert

    data = english_frames()

    def load(track, language="eng", **kwargs):
        del kwargs
        assert track == "a" and language == "eng"
        return data

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", load
    )
    load_checkpoint = modernbert._load_modernbert

    def load_local_checkpoint(name, labels, *, revision, seed, local_files_only):
        assert name == modernbert.DEFAULT_CHECKPOINT
        assert local_files_only
        return load_checkpoint(str(tiny_checkpoint), labels, seed=seed, local_files_only=True)

    monkeypatch.setattr(modernbert, "_load_modernbert", load_local_checkpoint)
    unregister_english_model("modernbert")
    assert main(
        [
            "train", "english", "--model", "modernbert", "--track", "a",
            "--device", "cpu", "--local-files-only", "--project-root", str(tmp_path),
            "--epochs", "2", "--seed", "0", "--run-id", "wired-modernbert", "--skip-test",
            "--monitor", "loss", "--batch-size", "3", "--max-length", "16",
            "--learning-rate", "0.002", "--threshold", "0.25",
            "--early-stopping-patience", "2", "--early-stopping-min-delta", "0.02",
        ]
    ) == 0
    run = tmp_path / "output/runs/wired-modernbert"
    assert not list(run.glob("test_*"))
    restored = ModernBertTrackA.load(run / "checkpoint", device="cpu")
    assert restored.threshold == 0.25
    assert restored.batch_size == 3
    assert restored.max_length == 16
    training = restored.metadata["training"]
    assert training["monitor"] == "loss"
    assert training["learning_rate"] == 0.002
    assert training["early_stopping_patience"] == 2
    assert training["early_stopping_min_delta"] == 0.02


def test_modernbert_rejects_track_b_before_data_load(tmp_path, monkeypatch):
    ensure_modernbert_registered()

    def explode(*args, **kwargs):
        del args, kwargs
        raise AssertionError("data was touched")

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", explode
    )
    with pytest.raises(ValueError, match="does not support track"):
        train_english(
            EnglishTrainingOptions(
                model="modernbert",
                project_root=tmp_path,
                track="b",
                device="cpu",
                run_id="modernbert-b",
            )
        )


def test_evaluate_english_scores_skip_test_run_once(
    tmp_path, tiny_checkpoint, monkeypatch
):
    data = english_frames()

    def load(track, language="eng", **kwargs):
        del kwargs
        assert track == "a" and language == "eng"
        return data

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", load
    )
    monkeypatch.setattr(ModernBertTrackA, "early_stopping_patience", 5)
    unregister_english_model("modernbert")
    from emotion_detection.models.english import register_english_model

    register_english_model(
        "modernbert",
        lambda options, dataset: ModernBertTrackA(
            label_names=dataset.label_names,
            model_name=str(tiny_checkpoint),
            revision=None,
            device=options.device,
            seed=options.seed,
            local_files_only=True,
            max_length=16,
            mixed_precision="no",
        ),
        tracks=("a",),
    )
    run = train_english(
        EnglishTrainingOptions(
            model="modernbert",
            project_root=tmp_path,
            track="a",
            device="cpu",
            epochs=2,
            seed=0,
            run_id="modernbert-eval-later",
            skip_test=True,
        )
    )
    for metadata_path in (run / "metadata.json", run / "checkpoint/metadata.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["training"]["mixed_precision"] = "bf16"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    report = evaluate_english_run(run, project_root=tmp_path, device="cpu")
    assert "macro_f1" in report["metrics"]
    assert report["training_precision"] == "bf16"
    assert report["inference_precision"] == "fp32"
    assert (run / "test_metrics.json").is_file()
    assert (run / "test_report.json").is_file()
    assert (run / "test_predictions.csv").is_file()
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["resources"]["test_seconds"] is not None
    assert metadata["resources"]["inference_precision"] == "fp32"
    with pytest.raises(FileExistsError, match="already exist"):
        evaluate_english_run(run, project_root=tmp_path, device="cpu")
