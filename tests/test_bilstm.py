"""Offline BiLSTM Track A tests use synthetic English frames only."""

import json

import pandas as pd
import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import AutoTokenizer, PreTrainedTokenizerFast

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
from emotion_detection.models.bilstm import (
    BiLstmTrackA,
    build_vocabulary,
    encode_text,
    ensure_bilstm_registered,
    tokenize,
)
from emotion_detection.models.english import (
    available_english_models,
    supported_english_tracks,
    unregister_english_model,
)
from emotion_detection.reference_baselines.transformer import (
    DEFAULT_MODERNBERT_NAME,
    MODEL_REVISIONS,
)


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
                    "text": f"happy sad day text {split} {index} anger fear joy",
                    **labels,
                }
            )
        return pd.DataFrame(records)

    splits = {
        "train": frame("train", 16),
        "dev": frame("dev", 6),
        "test": frame("test", 6),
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


def test_tokenize_and_vocabulary_are_train_only():
    assert tokenize("Happy Day!") == ["happy", "day"]
    vocabulary = build_vocabulary(
        ["happy day", "happy day", "rare once"], min_frequency=2, max_size=100
    )
    assert "happy" in vocabulary and "day" in vocabulary
    assert "rare" not in vocabulary


def test_ensure_registered_is_idempotent_and_track_a_only():
    unregister_english_model("bilstm")
    ensure_bilstm_registered()
    ensure_bilstm_registered()
    assert "bilstm" in available_english_models()
    assert supported_english_tracks("bilstm") == ("a",)


def test_fit_selects_best_development_epoch_and_predicts(tmp_path):
    data = english_frames()
    model = BiLstmTrackA(device="cpu", seed=0, max_length=32)
    model.early_stopping_patience = 5
    model.batch_size = 2
    dev = data.dev.iloc[:5]
    data.metadata["prepared_fingerprints"]["dev"] = prepared_fingerprint(dev)
    model.fit(
        data.train,
        dev,
        output_dir=tmp_path / "output/runs",
        run_id="bilstm-a",
        seed=0,
        epochs=3,
        monitor="macro_f1",
        data_metadata=data.metadata,
    )
    run = tmp_path / "output/runs/bilstm-a"
    history = (run / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 3
    selected = json.loads((run / "validation_report.json").read_text(encoding="utf-8"))
    assert selected["split"] == "dev"
    assert selected["monitor"] == "macro_f1"
    model.predict(dev)
    assert selected["metrics"]["loss"] == pytest.approx(model.evaluation_loss)
    assert (run / "checkpoint" / "model.pt").is_file()
    assert (run / "checkpoint" / "vocabulary.json").is_file()
    predicted = model.predict(data.test)
    assert predicted["id"].tolist() == data.test["id"].tolist()
    assert list(predicted.columns) == ["id", *ENGLISH_LABELS]
    assert model.evaluation_loss is not None
    restored = BiLstmTrackA.load(run / "checkpoint", device="cpu")
    again = restored.predict(data.test)
    assert again["id"].tolist() == predicted["id"].tolist()


def test_cli_bilstm_modernbert_tokenizer_uses_compact_vocab_and_loads_locally(
    tmp_path, monkeypatch
):
    tokens = ("[UNK]", "[CLS]", "[SEP]", "h", "a", "ha", "A", "Z", "!")
    backend = Tokenizer(
        BPE(
            {token: index for index, token in enumerate(tokens)},
            [("h", "a")],
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    source = tmp_path / "source-tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    ).save_pretrained(source)

    data = english_frames()
    data.train["text"] += " A!"
    data.dev["text"] += " Z Z"
    for split in ("train", "dev"):
        data.metadata["prepared_fingerprints"][split] = prepared_fingerprint(
            getattr(data, split)
        )
    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset",
        lambda *args, **kwargs: data,
    )
    load_tokenizer = AutoTokenizer.from_pretrained
    revision = MODEL_REVISIONS[DEFAULT_MODERNBERT_NAME]
    tokenizer_calls = []

    def load(path, **kwargs):
        tokenizer_calls.append((path, kwargs))
        if path == DEFAULT_MODERNBERT_NAME:
            assert kwargs["revision"] == revision
            assert kwargs["local_files_only"]
            return load_tokenizer(source, local_files_only=True)
        assert kwargs["local_files_only"]
        return load_tokenizer(path, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    arguments = [
        "train",
        "english",
        "--model",
        "bilstm",
        "--track",
        "a",
        "--bilstm-tokenizer",
        "modernbert",
        "--epochs",
        "1",
        "--device",
        "cpu",
        "--local-files-only",
        "--skip-test",
        "--run-id",
        "bpe",
    ]
    assert main([*arguments, "--project-root", str(tmp_path)]) == 0
    checkpoint = tmp_path / "output/runs/bpe/checkpoint"
    assert (checkpoint / "tokenizer/tokenizer.json").is_file()
    classifier = BiLstmTrackA.load(checkpoint, device="cpu")
    assert [path for path, _ in tokenizer_calls] == [
        DEFAULT_MODERNBERT_NAME,
        checkpoint / "tokenizer",
    ]
    assert classifier.metadata["tokenization"]["revision"] == revision
    vocabulary = classifier.vocabulary
    assert {"ha", "A", "!"}.issubset(vocabulary)
    assert {"Z", "[CLS]", "[SEP]"}.isdisjoint(vocabulary)
    assert classifier.model.embedding.num_embeddings == len(vocabulary)
    assert classifier.model.classifier.in_features == 512
    assert encode_text(
        "AZ!", vocabulary, max_length=256, tokenize_text=classifier._tokenize
    ) == [vocabulary["A"], vocabulary["<unk>"], vocabulary["!"]]
    assert classifier.predict_proba(data.dev)["id"].tolist() == data.dev["id"].tolist()


def test_bilstm_tokenizer_option_requires_bilstm(monkeypatch, capsys):
    def unexpected_load(*args, **kwargs):
        raise AssertionError("Training data must not be loaded")

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", unexpected_load
    )
    arguments = [
        "train",
        "english",
        "--model",
        "modernbert",
        "--track",
        "a",
        "--bilstm-tokenizer",
        "modernbert",
    ]
    assert main(arguments) == 2
    assert "--bilstm-tokenizer requires --model bilstm" in capsys.readouterr().err


def test_train_english_wires_bilstm(tmp_path, monkeypatch):
    data = english_frames()

    def load(track, language="eng", **kwargs):
        del kwargs
        assert track == "a" and language == "eng"
        return data

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", load
    )
    unregister_english_model("bilstm")
    ensure_bilstm_registered()
    run = train_english(
        EnglishTrainingOptions(
            model="bilstm",
            project_root=tmp_path,
            track="a",
            device="cpu",
            epochs=2,
            seed=0,
            run_id="wired-bilstm",
            skip_test=True,
            monitor="loss",
            batch_size=3,
            learning_rate=0.002,
            threshold=0.4,
            max_length=12,
            no_early_stopping=True,
        )
    )
    assert (run / "validation_report.json").is_file()
    assert not list(run.glob("test_*"))
    saved = BiLstmTrackA.load(run / "checkpoint", device="cpu")
    assert saved.max_length == 12
    assert saved.threshold == 0.4
    assert saved.batch_size == 3
    assert saved.metadata["training"]["learning_rate"] == 0.002
    assert saved.metadata["training"]["early_stopping_patience"] is None
    assert saved.metadata["training"]["epochs_completed"] == 2
    report = evaluate_english_run(run, project_root=tmp_path, device="cpu")
    assert "macro_f1" in report["metrics"]
    assert report["monitor"] == "loss"
    assert report["direction"] == "minimize"
    assert report["threshold"] == 0.4
    with pytest.raises(FileExistsError, match="already exist"):
        evaluate_english_run(run, project_root=tmp_path, device="cpu")


def test_bilstm_rejects_track_b_before_data_load(tmp_path, monkeypatch):
    ensure_bilstm_registered()

    def explode(*args, **kwargs):
        del args, kwargs
        raise AssertionError("data was touched")

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", explode
    )
    with pytest.raises(ValueError, match="does not support track"):
        train_english(
            EnglishTrainingOptions(
                model="bilstm",
                project_root=tmp_path,
                track="b",
                device="cpu",
                run_id="bilstm-b",
            )
        )


def test_bilstm_rejects_fractional_epochs_before_data_load(tmp_path):
    ensure_bilstm_registered()
    with pytest.raises(ValueError, match="positive whole number"):
        train_english(
            EnglishTrainingOptions(
                model="bilstm", track="a", project_root=tmp_path, epochs=1.5
            )
        )


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"monitor": "pearson"}, "monitor must be"),
        ({"no_early_stopping": True, "early_stopping_min_delta": 0.1}, "min-delta"),
        ({"enrichment": "goemotions", "enriched_data": "webis"}, "Choose either"),
    ],
)
def test_invalid_training_options_fail_before_preparing_data(
    tmp_path, monkeypatch, overrides, error
):
    ensure_bilstm_registered()

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid training options must not prepare data")

    monkeypatch.setattr("emotion_detection.datasets.prepare_reference_dataset", forbidden)
    with pytest.raises(ValueError, match=error):
        train_english(
            EnglishTrainingOptions(
                model="bilstm",
                track="a",
                project_root=tmp_path,
                prepare_data=True,
                **overrides,
            )
        )
