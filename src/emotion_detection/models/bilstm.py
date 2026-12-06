"""English Track A BiLSTM experiment model.

The vocabulary and embeddings are fit on training text only, using either the
original regex tokenizer or a frozen ModernBERT subword tokenizer.
"""

from __future__ import annotations

import json
import math
import platform
import re
from collections import Counter
from collections.abc import Callable, Iterable
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.evaluation.development import DevelopmentLog
from emotion_detection.models.english import (
    DEFAULT_EARLY_STOPPING_MIN_DELTA,
    DEFAULT_EARLY_STOPPING_PATIENCE,
    apply_training_overrides,
    available_english_models,
    register_english_model,
)
from emotion_detection.reference_baselines.data import validate_partition_separation
from emotion_detection.reference_baselines.tasks import BinaryEmotionTask
from emotion_detection.reference_baselines.training import (
    validate_training_control,
    whole_epoch_count,
)
from emotion_detection.reference_baselines.transformer import (
    DEFAULT_MODERNBERT_NAME,
    MODEL_REVISIONS,
    load_tensor_checkpoint,
    resolve_device,
)

MODEL_KEY = "bilstm"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\W\d_]+", re.UNICODE)
_TOKENIZATION_SCHEMES = {
    "regex": "lowercase-regex-alnum",
    "modernbert": "modernbert-bpe",
}
_MODERNBERT_TOKENIZER_REVISION = MODEL_REVISIONS[DEFAULT_MODERNBERT_NAME]


def ensure_bilstm_registered():
    """Register the model once. Safe to call from the CLI handler repeatedly."""
    if MODEL_KEY not in available_english_models():
        register_english_model(MODEL_KEY, build_bilstm, tracks=("a",))


def build_bilstm(options, dataset):
    """Factory for the English runner. Loads no weights until fit."""
    if options.track != "a":
        raise ValueError("bilstm currently supports English Track A only")
    if tuple(dataset.label_names) != ENGLISH_LABELS:
        raise ValueError(
            "bilstm requires the English anger, fear, joy, sadness, surprise schema"
        )
    model = BiLstmTrackA(
        label_names=dataset.label_names,
        device=options.device,
        seed=options.seed,
        max_length=options.max_length,
        tokenizer=options.bilstm_tokenizer or "regex",
        local_files_only=options.local_files_only,
    )
    return apply_training_overrides(model, options)


def validate_bilstm_tokenizer(name: str) -> None:
    """Reject unsupported BiLSTM tokenization modes before data preparation."""
    if name not in _TOKENIZATION_SCHEMES:
        raise ValueError("BiLSTM tokenizer must be 'regex' or 'modernbert'")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization; training vocabulary sees this form only."""
    if not isinstance(text, str):
        raise TypeError("Texts must be strings")
    return _TOKEN_RE.findall(text.lower())


def build_vocabulary(
    texts: Iterable[str],
    *,
    min_frequency: int = 2,
    max_size: int = 30000,
    tokenize_text: Callable[[str], list[str]] = tokenize,
) -> dict[str, int]:
    """Fit vocabulary on training texts only. Never include development or test."""
    counts = Counter()
    for text in texts:
        counts.update(tokenize_text(text))
    vocabulary = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, frequency in counts.most_common():
        if frequency < min_frequency:
            break
        if token in vocabulary:
            continue
        vocabulary[token] = len(vocabulary)
        if len(vocabulary) >= max_size:
            break
    return vocabulary


def encode_text(
    text: str,
    vocabulary: dict[str, int],
    *,
    max_length: int,
    tokenize_text: Callable[[str], list[str]] = tokenize,
) -> list[int]:
    tokens = tokenize_text(text)[:max_length]
    unk = vocabulary[UNK_TOKEN]
    if not tokens:
        return [unk]
    return [vocabulary.get(token, unk) for token in tokens]


class _TextLabelDataset(Dataset):
    def __init__(self, texts, labels, vocabulary, *, max_length, tokenize_text):
        self.encoded = [
            torch.tensor(
                encode_text(
                    text, vocabulary, max_length=max_length, tokenize_text=tokenize_text
                ),
                dtype=torch.long,
            )
            for text in texts
        ]
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, index):
        return self.encoded[index], self.labels[index]


def _collate_batch(batch):
    sequences, labels = zip(*batch, strict=True)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True, padding_value=0)
    return padded, lengths, torch.stack(labels)


class BiLstmEncoder(nn.Module):
    """Embedding + bidirectional LSTM + attention pool + multilabel logits."""

    def __init__(
        self,
        vocab_size,
        *,
        num_labels,
        embedding_dim=200,
        hidden_size=256,
        num_layers=1,
        dropout=0.3,
        pad_index=0,
    ):
        super().__init__()
        self.pad_index = pad_index
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_index
        )
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden_size * 2, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)

    def forward(self, token_ids, lengths):
        embedded = self.dropout(self.embedding(token_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        outputs, _ = self.lstm(packed)
        sequence, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        scores = self.attention(sequence).squeeze(-1)
        mask = token_ids.eq(self.pad_index)
        scores = scores.masked_fill(mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return self.classifier(self.dropout(pooled))


class BiLstmTrackA:
    """Train a BiLSTM multilabel emotion classifier on prepared English Track A."""

    learning_rate = 1e-3
    batch_size = 32
    embedding_dim = 200
    hidden_size = 256
    num_layers = 1
    dropout = 0.3
    min_frequency = 2
    max_vocab_size = 30000
    threshold = 0.5
    early_stopping_patience = DEFAULT_EARLY_STOPPING_PATIENCE
    early_stopping_min_delta = DEFAULT_EARLY_STOPPING_MIN_DELTA
    max_grad_norm = 1.0

    def __init__(
        self,
        *,
        label_names=ENGLISH_LABELS,
        device="auto",
        seed=42,
        max_length=256,
        tokenizer="regex",
        local_files_only=False,
    ):
        if tuple(label_names) != ENGLISH_LABELS:
            raise ValueError(
                "bilstm requires the English anger, fear, joy, sadness, surprise schema"
            )
        if not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        validate_bilstm_tokenizer(tokenizer)
        self.label_names = tuple(label_names)
        self.device = device
        self.seed = seed
        self.max_length = max_length
        self.tokenizer_name = tokenizer
        self.local_files_only = local_files_only
        self._subword_tokenizer = None
        self.task = BinaryEmotionTask()
        self.model = None
        self.vocabulary = None
        self.run_dir = None
        self.metadata = {}
        self.positive_class_weights = None
        self.evaluation_loss = None
        self.inference_precision = "fp32"
        self._fitted = False

    def _tokenize(self, text: str) -> list[str]:
        if self._subword_tokenizer is None:
            return tokenize(text)
        return self._subword_tokenizer.tokenize(text, add_special_tokens=False)

    def fit(
        self,
        train_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        *,
        output_dir,
        run_id,
        seed,
        epochs,
        monitor,
        data_metadata=None,
    ):
        if not isinstance(train_data, pd.DataFrame) or not isinstance(
            validation_data, pd.DataFrame
        ):
            raise TypeError("Expected already-loaded pandas DataFrames")
        validate_training_control(
            monitor, self.early_stopping_patience, self.early_stopping_min_delta
        )
        epoch_count = whole_epoch_count(epochs)
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ValueError("run_id must be a simple name, not a path")

        names = self.label_names
        self.task.validate(train_data, names)
        self.task.validate(validation_data, names)
        validate_partition_separation(train_data, validation_data)
        provenance = dict(data_metadata or {})
        json.dumps(provenance, allow_nan=False)

        device = resolve_device(self.device)
        self.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        run_dir = Path(output_dir) / run_id
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
        if self.tokenizer_name == "modernbert":
            self._subword_tokenizer = AutoTokenizer.from_pretrained(
                DEFAULT_MODERNBERT_NAME,
                revision=_MODERNBERT_TOKENIZER_REVISION,
                use_fast=True,
                local_files_only=self.local_files_only,
            )
        run_dir.mkdir(parents=True, exist_ok=False)
        self.run_dir = run_dir
        training_dir = run_dir / "training"
        training_dir.mkdir()

        self.vocabulary = build_vocabulary(
            train_data["text"].tolist(),
            min_frequency=self.min_frequency,
            max_size=self.max_vocab_size,
            tokenize_text=self._tokenize,
        )
        targets = self.task.targets(train_data, names)
        validation_targets = self.task.targets(validation_data, names)
        weights = self.task.weights(targets, len(names))
        self.positive_class_weights = weights

        train_loader = DataLoader(
            _TextLabelDataset(
                train_data["text"].tolist(),
                targets,
                self.vocabulary,
                max_length=self.max_length,
                tokenize_text=self._tokenize,
            ),
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=_collate_batch,
        )
        validation_loader = DataLoader(
            _TextLabelDataset(
                validation_data["text"].tolist(),
                validation_targets,
                self.vocabulary,
                max_length=self.max_length,
                tokenize_text=self._tokenize,
            ),
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=_collate_batch,
        )

        self.model = BiLstmEncoder(
            len(self.vocabulary),
            num_labels=len(names),
            embedding_dim=self.embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            pad_index=self.vocabulary[PAD_TOKEN],
        ).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        development = DevelopmentLog(
            run_dir,
            track="a",
            label_names=names,
            monitor=monitor,
            threshold=self.threshold,
        )

        parameter_count = sum(
            parameter.numel() for parameter in self.model.parameters()
        )
        self.metadata = {
            "schema_version": 1,
            "experiment": "english",
            "track": "a",
            "model": MODEL_KEY,
            "model_name": "bilstm-attention",
            "label_names": list(names),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "seed": seed,
            "parameter_count": int(parameter_count),
            "vocabulary_size": len(self.vocabulary),
            "tokenization": {
                "scheme": _TOKENIZATION_SCHEMES[self.tokenizer_name],
                "min_frequency": self.min_frequency,
                "max_vocab_size": self.max_vocab_size,
                "fitted_on": "train_only",
            },
            "architecture": {
                "embedding_dim": self.embedding_dim,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "pooling": "additive_attention",
                "bidirectional": True,
            },
            "environment": {
                "python": platform.python_version(),
                "cuda_runtime": torch.version.cuda,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                **{
                    package: version(package)
                    for package in (
                        "torch",
                        "numpy",
                        "pandas",
                        "scikit-learn",
                    )
                },
            },
            "data": {
                "train_rows": len(train_data),
                "validation_rows": len(validation_data),
                "validation_role": "dev",
                "provenance": provenance,
            },
            "training": {
                "epochs": epoch_count,
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "mixed_precision": "no",
                "device": device,
                "positive_class_weights": weights.tolist(),
                "optimizer": "adam",
                "weight_decay": 0.0,
                "monitor": monitor,
                "monitor_direction": "minimize" if monitor == "loss" else "maximize",
                "early_stopping_patience": self.early_stopping_patience,
                "early_stopping_min_delta": self.early_stopping_min_delta,
                "max_grad_norm": self.max_grad_norm,
            },
        }
        if self._subword_tokenizer is not None:
            self.metadata["tokenization"].update(
                model_name=DEFAULT_MODERNBERT_NAME,
                revision=_MODERNBERT_TOKENIZER_REVISION,
                add_special_tokens=False,
            )
            self.metadata["environment"].update(
                transformers=version("transformers"), tokenizers=version("tokenizers")
            )
        (run_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        best_score = -math.inf
        patience_left = self.early_stopping_patience
        stopped_early = False
        for epoch in range(1, epoch_count + 1):
            self.model.train()
            for token_ids, lengths, batch_labels in train_loader:
                token_ids = token_ids.to(device)
                lengths = lengths.to(device)
                batch_labels = batch_labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(token_ids, lengths)
                loss = self.task.loss(
                    logits, batch_labels, weights.to(device)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                optimizer.step()

            targets_np, predictions_np, dev_loss = self._evaluate_loader(
                validation_loader, device=device, labels=validation_targets
            )
            record = development.record_epoch(
                epoch=epoch,
                targets=targets_np,
                predictions=predictions_np,
                loss=dev_loss,
                global_step=epoch,
            )
            metric_value = record["metrics"][monitor]
            score = -metric_value if monitor == "loss" else metric_value
            if patience_left is not None:
                if score - best_score > self.early_stopping_min_delta:
                    patience_left = self.early_stopping_patience
                else:
                    patience_left -= 1
                best_score = max(best_score, score)
            epoch_dir = training_dir / f"checkpoint-{epoch}"
            epoch_dir.mkdir()
            self._write_weights(epoch_dir / "model.pt")
            if patience_left == 0 and epoch < epoch_count:
                stopped_early = True
                break

        selected = development.select_best()
        best_epoch = int(selected["epoch"])
        best_dir = training_dir / f"checkpoint-{best_epoch}"
        if not (best_dir / "model.pt").is_file():
            raise RuntimeError(
                f"Selected development checkpoint is missing: {best_dir.name}"
            )
        self._load_weights(best_dir / "model.pt", device=device)
        self.model.eval()
        self.metadata["training"].update(
            {
                "best_epoch": float(best_epoch),
                "global_step": best_epoch,
                f"selected_checkpoint_{monitor}": selected["metrics"][monitor],
                "selected_checkpoint_loss": selected["metrics"]["loss"],
                "best_checkpoint": str(best_dir),
                "epochs_completed": float(len(development.history)),
                "stopped_early": stopped_early,
                "stopping_reason": "early_stopping" if stopped_early else "epoch_limit",
            }
        )
        self._fitted = True
        self.save(run_dir / "checkpoint")
        (run_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return self

    def _evaluate_loader(self, loader, *, device, labels):
        self.model.eval()
        loss_sum = 0.0
        logits_batches = []
        weights = self.positive_class_weights.to(device)
        with torch.inference_mode():
            for token_ids, lengths, batch_labels in loader:
                token_ids = token_ids.to(device)
                lengths = lengths.to(device)
                batch_labels = batch_labels.to(device)
                logits = self.model(token_ids, lengths)
                loss_sum += self.task.loss(logits, batch_labels, weights).item() * len(
                    batch_labels
                )
                logits_batches.append(logits.cpu())
        logits = torch.cat(logits_batches, dim=0)
        predictions = self.task.decode(
            logits.numpy(), len(self.label_names), self.threshold
        )
        return np.asarray(labels), predictions, loss_sum / len(labels)

    def _write_weights(self, path):
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "vocabulary": self.vocabulary,
                "label_names": list(self.label_names),
                "architecture": self.metadata["architecture"],
                "max_length": self.max_length,
                "threshold": self.threshold,
            },
            path,
        )

    def _load_weights(self, path, *, device):
        payload = load_tensor_checkpoint(path)
        self.vocabulary = payload["vocabulary"]
        architecture = payload["architecture"]
        self.model = BiLstmEncoder(
            len(self.vocabulary),
            num_labels=len(self.label_names),
            embedding_dim=architecture["embedding_dim"],
            hidden_size=architecture["hidden_size"],
            num_layers=architecture["num_layers"],
            dropout=architecture["dropout"],
            pad_index=self.vocabulary[PAD_TOKEN],
        ).to(device)
        self.model.load_state_dict(payload["model_state"])
        self.max_length = int(payload.get("max_length", self.max_length))
        self.threshold = float(payload.get("threshold", self.threshold))

    def save(self, checkpoint_dir):
        self._require_fitted()
        path = Path(checkpoint_dir)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"Checkpoint directory is not empty: {path}")
        path.mkdir(parents=True, exist_ok=True)
        self._write_weights(path / "model.pt")
        if self._subword_tokenizer is not None:
            self._subword_tokenizer.save_pretrained(path / "tokenizer")
        (path / "vocabulary.json").write_text(
            json.dumps(self.vocabulary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (path / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, checkpoint_dir, *, device="auto"):
        path = Path(checkpoint_dir)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("experiment") != "english"
            or metadata.get("track") != "a"
            or metadata.get("model") != MODEL_KEY
        ):
            raise ValueError("Checkpoint is not an English BiLSTM Track A export")
        labels = tuple(metadata["label_names"])
        if labels != ENGLISH_LABELS:
            raise ValueError(
                "bilstm requires the English anger, fear, joy, sadness, surprise schema"
            )
        weights = metadata.get("training", {}).get("positive_class_weights")
        if not isinstance(weights, list) or len(weights) != len(labels):
            raise ValueError("Checkpoint metadata is missing positive class weights")
        if not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in weights
        ):
            raise ValueError("Checkpoint metadata is missing positive class weights")
        scheme = metadata.get("tokenization", {}).get(
            "scheme", _TOKENIZATION_SCHEMES["regex"]
        )
        tokenizer_names = {
            saved_scheme: name for name, saved_scheme in _TOKENIZATION_SCHEMES.items()
        }
        if scheme not in tokenizer_names:
            raise ValueError(
                f"Unsupported BiLSTM checkpoint tokenization scheme: {scheme!r}"
            )
        resolved = resolve_device(device)
        classifier = cls(
            label_names=labels,
            device=resolved,
            seed=metadata.get("seed", 42),
            max_length=metadata["max_length"],
            tokenizer=tokenizer_names[scheme],
        )
        if classifier.tokenizer_name == "modernbert":
            classifier._subword_tokenizer = AutoTokenizer.from_pretrained(
                path / "tokenizer", local_files_only=True, use_fast=True
            )
        classifier.metadata = metadata
        classifier.batch_size = metadata["training"].get("batch_size", cls.batch_size)
        classifier.positive_class_weights = torch.tensor(weights, dtype=torch.float32)
        classifier.inference_precision = "fp32"
        classifier._load_weights(path / "model.pt", device=resolved)
        classifier.model.eval()
        classifier.run_dir = path.parent
        classifier._fitted = True
        return classifier

    def predict_proba(self, data: pd.DataFrame, *, batch_size=None) -> pd.DataFrame:
        """Return id and per-emotion sigmoid probabilities in input order."""
        logits = self._predict_logits(data, batch_size=batch_size)
        result = logits[["id"]].copy()
        if data.empty:
            for name in self.label_names:
                result[name] = pd.Series(index=data.index, dtype=float)
            return result
        values = torch.tensor(
            logits[list(self.label_names)].to_numpy(), dtype=torch.float32
        ).sigmoid()
        for index, name in enumerate(self.label_names):
            result[name] = values[:, index].numpy()
        return result

    def predict(self, data: pd.DataFrame, *, batch_size=None) -> pd.DataFrame:
        logits = self._predict_logits(data, batch_size=batch_size)
        result = logits[["id"]].copy()
        if data.empty:
            for name in self.label_names:
                result[name] = pd.Series(index=data.index, dtype="int64")
            self.evaluation_loss = 0.0
            return result
        values = torch.tensor(
            logits[list(self.label_names)].to_numpy(), dtype=torch.float32
        )
        predicted = self.task.decode(
            values.numpy(), len(self.label_names), self.threshold
        )
        for index, name in enumerate(self.label_names):
            result[name] = predicted[:, index]
        if set(self.label_names).issubset(data.columns):
            targets = torch.from_numpy(self.task.targets(data, self.label_names))
            self.evaluation_loss = float(
                self.task.loss(values, targets, self.positive_class_weights)
            )
        else:
            self.evaluation_loss = None
        return result

    def _predict_logits(self, data: pd.DataFrame, *, batch_size=None) -> pd.DataFrame:
        self._require_fitted()
        self.task.validate(data, self.label_names, require_labels=False, allow_empty=True)
        batch_size = self.batch_size if batch_size is None else batch_size
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        result = data[["id"]].copy()
        if data.empty:
            for name in self.label_names:
                result[name] = pd.Series(index=data.index, dtype=float)
            return result

        device = next(self.model.parameters()).device
        encoded = [
            torch.tensor(
                encode_text(
                    text,
                    self.vocabulary,
                    max_length=self.max_length,
                    tokenize_text=self._tokenize,
                ),
                dtype=torch.long,
            )
            for text in data["text"].tolist()
        ]
        logits_batches = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(encoded), batch_size):
                chunk = encoded[start : start + batch_size]
                lengths = torch.tensor(
                    [len(sequence) for sequence in chunk], dtype=torch.long
                )
                token_ids = pad_sequence(chunk, batch_first=True, padding_value=0).to(
                    device
                )
                lengths = lengths.to(device)
                logits_batches.append(self.model(token_ids, lengths).cpu())
        logits = torch.cat(logits_batches, dim=0)
        for index, name in enumerate(self.label_names):
            result[name] = logits[:, index].numpy()
        return result

    def _require_fitted(self):
        if not self._fitted:
            raise RuntimeError("Fit the classifier or load a saved checkpoint first")
