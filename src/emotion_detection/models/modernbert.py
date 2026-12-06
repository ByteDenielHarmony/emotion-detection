"""English Track A ModernBERT experiment model.

This is separate from the XLM-RoBERTa reference baseline. The English runner
loads prepared data; this module only fits and predicts.
"""

from __future__ import annotations

import json
import math
import platform
import re
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import EarlyStoppingCallback, TrainingArguments, set_seed
from transformers.trainer_callback import TrainerCallback

from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.evaluation.development import DevelopmentLog
from emotion_detection.models.english import (
    DEFAULT_EARLY_STOPPING_MIN_DELTA,
    DEFAULT_EARLY_STOPPING_PATIENCE,
    apply_training_overrides,
    available_english_models,
    register_english_model,
)
from emotion_detection.reference_baselines.data import (
    EmotionDataCollator,
    TokenizedEmotionDataset,
    validate_partition_separation,
)
from emotion_detection.reference_baselines.tasks import BinaryEmotionTask
from emotion_detection.reference_baselines.training import validate_training_control
from emotion_detection.reference_baselines.transformer import (
    DEFAULT_MODERNBERT_NAME,
    MODEL_REVISIONS,
    ReferenceTrainer,
    load_sequence_classifier,
    load_with_portable_attention,
    resolve_device,
    resolve_precision,
)

MODEL_KEY = "modernbert"
DEFAULT_CHECKPOINT = DEFAULT_MODERNBERT_NAME
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def ensure_modernbert_registered():
    """Register the model once. Safe to call from the CLI handler repeatedly."""
    if MODEL_KEY not in available_english_models():
        register_english_model(MODEL_KEY, build_modernbert, tracks=("a",))


def build_modernbert(options, dataset):
    """Factory for the English runner. Loads no weights until fit."""
    if options.track != "a":
        raise ValueError("modernbert currently supports English Track A only")
    if tuple(dataset.label_names) != ENGLISH_LABELS:
        raise ValueError(
            "modernbert requires the English anger, fear, joy, sadness, surprise schema"
        )
    model = ModernBertTrackA(
        label_names=dataset.label_names,
        device=options.device,
        seed=options.seed,
        max_length=options.max_length,
        local_files_only=options.local_files_only,
    )
    return apply_training_overrides(model, options)


def _load_modernbert(
    model_name,
    label_names,
    *,
    revision=None,
    seed=42,
    local_files_only=False,
):
    checkpoint, attention = load_with_portable_attention(
        load_sequence_classifier,
        model_name,
        label_names=label_names,
        revision=revision,
        seed=seed,
        local_files_only=local_files_only,
    )
    return (*checkpoint, attention)


class _DevelopmentEpochCallback(TrainerCallback):
    """Write one DevelopmentLog record per epoch from Trainer evaluation."""

    def __init__(self, log: DevelopmentLog):
        self.log = log
        self.pending = None

    def capture(self, labels, predictions):
        self.pending = (np.asarray(labels), np.asarray(predictions))

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        del control, kwargs
        # Match DevelopmentLog's latest-wins tie policy before Trainer rotates
        # checkpoints. The early-stopping callback still treats ties as flat.
        score = metrics.get(f"eval_{self.log.monitor}")
        if score is not None and score == state.best_metric:
            if hasattr(state, "best_global_step"):
                state.best_global_step = state.global_step
            else:
                state.best_model_checkpoint = str(
                    Path(args.output_dir) / f"checkpoint-{state.global_step}"
                )
        if not state.is_world_process_zero:
            return
        if self.pending is None:
            raise RuntimeError("Development diagnostics require evaluation predictions")
        targets, predictions = self.pending
        self.pending = None
        loss = metrics.get("eval_loss")
        if loss is None or not math.isfinite(loss):
            raise ValueError("Development loss must be finite")
        self.log.record_epoch(
            epoch=state.epoch,
            targets=targets,
            predictions=predictions,
            loss=float(loss),
            global_step=state.global_step,
        )


class ModernBertTrackA:
    """Fine-tune ModernBERT for English multilabel emotion presence."""

    learning_rate = 1e-5
    batch_size = 2
    gradient_accumulation_steps = 4
    threshold = 0.5
    early_stopping_patience = DEFAULT_EARLY_STOPPING_PATIENCE
    early_stopping_min_delta = DEFAULT_EARLY_STOPPING_MIN_DELTA
    gradient_checkpointing = True

    def __init__(
        self,
        *,
        label_names=ENGLISH_LABELS,
        model_name=DEFAULT_CHECKPOINT,
        revision=None,
        device="auto",
        seed=42,
        local_files_only=False,
        mixed_precision="auto",
        max_length=256,
    ):
        if tuple(label_names) != ENGLISH_LABELS:
            raise ValueError(
                "modernbert requires the English anger, fear, joy, sadness, surprise schema"
            )
        if not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        self.label_names = tuple(label_names)
        self.model_name = model_name
        self.revision = (
            revision if revision is not None else MODEL_REVISIONS.get(model_name)
        )
        self.device = device
        self.seed = seed
        self.local_files_only = local_files_only
        self.mixed_precision = mixed_precision
        self.max_length = max_length
        self.task = BinaryEmotionTask()
        self.model = None
        self.tokenizer = None
        self.run_dir = None
        self.metadata = {}
        self.positive_class_weights = None
        self.evaluation_loss = None
        self.inference_precision = "fp32"
        self._attn_implementation = None
        self._fitted = False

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
        if not math.isfinite(epochs) or epochs <= 0:
            raise ValueError("epochs must be positive and finite")
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ValueError("run_id must be a simple name, not a path")
        names = self.label_names
        self.task.validate(train_data, names)
        self.task.validate(validation_data, names)
        validate_partition_separation(train_data, validation_data)
        provenance = dict(data_metadata or {})
        json.dumps(provenance, allow_nan=False)

        device = resolve_device(self.device)
        precision = resolve_precision(self.mixed_precision, device)
        self.inference_precision = "fp32" if precision == "no" else precision
        self.seed = seed
        set_seed(seed)

        run_dir = Path(output_dir) / run_id
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        self.run_dir = run_dir

        (
            self.model,
            self.tokenizer,
            resolved_revision,
            attention,
        ) = _load_modernbert(
            self.model_name,
            names,
            revision=None if Path(self.model_name).is_dir() else self.revision,
            seed=seed,
            local_files_only=self.local_files_only,
        )
        self._attn_implementation = attention
        if self.tokenizer.pad_token_id is None:
            raise ValueError("The checkpoint tokenizer must define a padding token")
        if self.max_length > self.tokenizer.model_max_length:
            raise ValueError("max_length exceeds the tokenizer's supported context")

        targets = self.task.targets(train_data, names)
        validation_targets = self.task.targets(validation_data, names)
        weights = self.task.weights(targets, len(names))
        self.positive_class_weights = weights
        train_dataset = TokenizedEmotionDataset(
            train_data["text"],
            self.tokenizer,
            labels=targets,
            max_length=self.max_length,
        )
        validation_dataset = TokenizedEmotionDataset(
            validation_data["text"],
            self.tokenizer,
            labels=validation_targets,
            max_length=self.max_length,
        )

        development = DevelopmentLog(
            run_dir,
            track="a",
            label_names=names,
            monitor=monitor,
            threshold=self.threshold,
        )
        reporting = _DevelopmentEpochCallback(development)

        def compute_metrics(prediction):
            decoded = self.task.decode(
                prediction.predictions, len(names), self.threshold
            )
            reporting.capture(prediction.label_ids, decoded)
            return development.task.report(
                prediction.label_ids, decoded, names
            )["metrics"]

        parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        self.metadata = {
            "schema_version": 1,
            "experiment": "english",
            "track": "a",
            "model": MODEL_KEY,
            "model_name": self.model_name,
            "model_revision": resolved_revision,
            "attn_implementation": attention,
            "label_names": list(names),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "seed": seed,
            "parameter_count": int(parameter_count),
            "capacity_note": (
                "The ModernBERT checkpoint and Stage 1 XLM-RoBERTa-large differ "
                "in parameter count and pretraining"
            ),
            "environment": {
                "python": platform.python_version(),
                "cuda_runtime": torch.version.cuda,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                **{
                    package: version(package)
                    for package in (
                        "torch",
                        "transformers",
                        "accelerate",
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
                "epochs": epochs,
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "gradient_checkpointing": self.gradient_checkpointing,
                "mixed_precision": precision,
                "device": device,
                "positive_class_weights": weights.tolist(),
                "optimizer": "adamw_torch",
                "weight_decay": 0.0,
                "monitor": monitor,
                "monitor_direction": "minimize" if monitor == "loss" else "maximize",
                "early_stopping_patience": self.early_stopping_patience,
                "early_stopping_min_delta": self.early_stopping_min_delta,
            },
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        args = TrainingArguments(
            output_dir=str(run_dir / "training"),
            num_train_epochs=epochs,
            learning_rate=self.learning_rate,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            gradient_checkpointing=self.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model=monitor,
            greater_is_better=monitor != "loss",
            optim="adamw_torch",
            weight_decay=0.0,
            fp16=precision == "fp16",
            bf16=precision == "bf16",
            use_cpu=device == "cpu",
            dataloader_pin_memory=device == "cuda",
            seed=seed,
            data_seed=seed,
            report_to="none",
            logging_strategy="epoch",
        )
        callbacks = [reporting]
        early_stopping = None
        if self.early_stopping_patience is not None:
            early_stopping = EarlyStoppingCallback(
                early_stopping_patience=self.early_stopping_patience,
                early_stopping_threshold=self.early_stopping_min_delta,
            )
            callbacks.insert(0, early_stopping)
        trainer = ReferenceTrainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            processing_class=self.tokenizer,
            data_collator=EmotionDataCollator(self.tokenizer),
            compute_metrics=compute_metrics,
            pos_weights=weights,
            task=self.task,
            callbacks=callbacks,
        )
        trainer.train()
        selected = development.select_best()
        checkpoint_step = int(selected["global_step"])
        best_dir = trainer.state.best_model_checkpoint
        if best_dir is None or Path(best_dir).name != f"checkpoint-{checkpoint_step}":
            raise RuntimeError("Trainer restored a different development checkpoint")
        self.model = trainer.model
        self.model.eval()
        stopped_early = (
            early_stopping is not None
            and early_stopping.early_stopping_patience_counter
            >= early_stopping.early_stopping_patience
            and trainer.state.global_step < trainer.state.max_steps
        )
        self.metadata["training"].update(
            {
                "best_epoch": selected["epoch"],
                "global_step": checkpoint_step,
                f"selected_checkpoint_{monitor}": selected["metrics"][monitor],
                "selected_checkpoint_loss": selected["metrics"]["loss"],
                "best_checkpoint": str(best_dir),
                "epochs_completed": trainer.state.epoch,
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

    def save(self, checkpoint_dir):
        self._require_fitted()
        path = Path(checkpoint_dir)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"Checkpoint directory is not empty: {path}")
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        (path / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, checkpoint_dir, *, device="auto"):
        """Restore a fitted ModernBERT Track A checkpoint without downloading data."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(checkpoint_dir)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("experiment") != "english"
            or metadata.get("track") != "a"
            or metadata.get("model") != MODEL_KEY
        ):
            raise ValueError("Checkpoint is not an English ModernBERT Track A export")
        labels = tuple(metadata["label_names"])
        if labels != ENGLISH_LABELS:
            raise ValueError(
                "modernbert requires the English anger, fear, joy, sadness, surprise schema"
            )
        weights = metadata.get("training", {}).get("positive_class_weights")
        if not isinstance(weights, list) or len(weights) != len(labels):
            raise ValueError("Checkpoint metadata is missing positive class weights")
        if not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in weights
        ):
            raise ValueError("Checkpoint metadata is missing positive class weights")
        resolved = resolve_device(device)
        training_precision = metadata.get("training", {}).get("mixed_precision") or "no"
        if training_precision == "fp32":
            training_precision = "no"
        if training_precision not in {"no", "fp16", "bf16"}:
            raise ValueError("Unsupported mixed_precision in checkpoint metadata")
        precision = (
            resolve_precision(training_precision, resolved) if resolved == "cuda" else "no"
        )
        classifier = cls(
            label_names=labels,
            model_name=metadata["model_name"],
            revision=metadata.get("model_revision"),
            device=resolved,
            seed=metadata.get("seed", 42),
            local_files_only=True,
            mixed_precision=precision,
            max_length=metadata["max_length"],
        )
        classifier.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True
        )
        classifier.model, attention = load_with_portable_attention(
            AutoModelForSequenceClassification.from_pretrained,
            path,
            preferred=metadata.get("attn_implementation"),
            local_files_only=True,
        )
        expected = dict(enumerate(labels))
        if classifier.model.config.id2label != expected:
            raise ValueError("Saved model and metadata disagree on emotion label order")
        classifier.model.to(resolved)
        classifier.model.eval()
        classifier.positive_class_weights = torch.tensor(
            weights, dtype=torch.float32
        )
        classifier.metadata = metadata
        classifier.threshold = metadata.get("threshold", cls.threshold)
        classifier.batch_size = metadata["training"].get("batch_size", cls.batch_size)
        classifier.inference_precision = "fp32" if precision == "no" else precision
        classifier._attn_implementation = attention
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

        dataset = TokenizedEmotionDataset(
            data["text"], self.tokenizer, max_length=self.max_length
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=EmotionDataCollator(self.tokenizer),
        )
        device = next(self.model.parameters()).device
        self.model.eval()
        batches = []
        context = torch.inference_mode()
        autocast = (
            torch.autocast(
                device.type,
                dtype=torch.bfloat16
                if self.inference_precision == "bf16"
                else torch.float16,
            )
            if device.type == "cuda" and self.inference_precision in {"bf16", "fp16"}
            else nullcontext()
        )
        with context, autocast:
            for batch in loader:
                batch = {name: value.to(device) for name, value in batch.items()}
                batches.append(self.model(**batch).logits.float().cpu())
        logits = torch.cat(batches, dim=0)
        for index, name in enumerate(self.label_names):
            result[name] = logits[:, index].numpy()
        return result

    def _require_fitted(self):
        if not self._fitted:
            raise RuntimeError("Fit the classifier or load a saved checkpoint first")
