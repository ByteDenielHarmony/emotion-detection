"""Joint English presence+intensity ModernBERT experiment model.

Separate from official reference Track A/B/C baselines. Presence and intensity
heads share one encoder for the joint objective; single-head presence or
intensity variants reuse the same recipe on the same joint frames.
"""

from __future__ import annotations

import json
import math
import platform
import re
from importlib.metadata import version
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, set_seed

from emotion_detection.datasets.joint import (
    intensity_targets,
    presence_columns,
    presence_targets,
    validate_joint_frame,
)
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.evaluation.metrics import (
    intensity_diagnostics,
    multilabel_diagnostics,
)
from emotion_detection.evaluation.reporting import format_classification_report
from emotion_detection.reference_baselines.data import validate_partition_separation
from emotion_detection.reference_baselines.training import whole_epoch_count
from emotion_detection.reference_baselines.transformer import (
    DEFAULT_MODERNBERT_NAME,
    MODEL_REVISIONS,
    load_tensor_checkpoint,
    load_with_portable_attention,
    resolve_device,
)

MODEL_KEY = "joint-modernbert"
DEFAULT_CHECKPOINT = DEFAULT_MODERNBERT_NAME
OBJECTIVES = ("joint", "presence", "intensity")
EXPERIMENT_BY_OBJECTIVE = {
    "joint": "joint-ab",
    "presence": "joint-ab-presence",
    "intensity": "joint-ab-intensity",
}
DEFAULT_MONITOR_BY_OBJECTIVE = {
    "joint": "joint_score",
    "presence": "macro_f1",
    "intensity": "pearson",
}
MONITORS_BY_OBJECTIVE = {
    "joint": frozenset({"joint_score", "macro_f1", "pearson", "loss"}),
    "presence": frozenset({"macro_f1", "loss"}),
    "intensity": frozenset({"pearson", "loss"}),
}
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def resolve_objective(value) -> str:
    if value not in OBJECTIVES:
        raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}")
    return value


def experiment_for_objective(objective: str) -> str:
    return EXPERIMENT_BY_OBJECTIVE[resolve_objective(objective)]


def default_monitor_for_objective(objective: str) -> str:
    return DEFAULT_MONITOR_BY_OBJECTIVE[resolve_objective(objective)]


def objective_from_experiment(experiment) -> str:
    if experiment in {None, "joint-ab"}:
        return "joint"
    for objective, name in EXPERIMENT_BY_OBJECTIVE.items():
        if name == experiment:
            return objective
    raise ValueError(f"Unsupported joint experiment: {experiment}")


class JointModernBertEncoder(nn.Module):
    """ModernBERT encoder with optional presence and 4-way intensity heads."""

    def __init__(self, encoder: nn.Module, num_emotions: int, *, objective="joint"):
        super().__init__()
        self.objective = resolve_objective(objective)
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.presence_head = (
            nn.Linear(hidden, num_emotions)
            if self.objective in {"joint", "presence"}
            else None
        )
        self.intensity_head = (
            nn.Linear(hidden, num_emotions * 4)
            if self.objective in {"joint", "intensity"}
            else None
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        presence_logits = (
            self.presence_head(pooled) if self.presence_head is not None else None
        )
        intensity_logits = (
            self.intensity_head(pooled) if self.intensity_head is not None else None
        )
        return presence_logits, intensity_logits


class _JointDataset(Dataset):
    def __init__(self, frame, tokenizer, *, max_length, label_names):
        self.texts = frame["text"].tolist()
        self.presence = presence_targets(frame, label_names)
        self.intensity = intensity_targets(frame, label_names)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "presence": self.presence[index],
            "intensity": self.intensity[index],
        }


def _collate(batch, *, pad_token_id):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    for item in batch:
        pad = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(item["attention_mask"] + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "presence": torch.tensor(
            np.stack([item["presence"] for item in batch]), dtype=torch.float32
        ),
        "intensity": torch.tensor(
            np.stack([item["intensity"] for item in batch]), dtype=torch.long
        ),
    }


def joint_score(macro_f1: float, pearson: float) -> float:
    """Fixed development monitor: equal-weight mean of macro-F1 and Pearson."""
    return 0.5 * float(macro_f1) + 0.5 * float(pearson)


def presence_class_weights(targets: np.ndarray) -> torch.Tensor:
    positives = targets.sum(axis=0)
    negatives = targets.shape[0] - positives
    weights = np.ones(targets.shape[1], dtype=np.float32)
    for index, positive in enumerate(positives):
        if positive > 0:
            weights[index] = negatives[index] / positive
    return torch.tensor(weights, dtype=torch.float32)


class JointModernBert:
    """Fine-tune ModernBERT for joint or single-head English A+B objectives."""

    learning_rate = 1e-5
    batch_size = 2
    gradient_accumulation_steps = 4
    threshold = 0.5
    presence_loss_weight = 1.0
    intensity_loss_weight = 1.0
    early_stopping_patience = 3
    early_stopping_min_delta = 0.001
    max_grad_norm = 1.0

    def __init__(
        self,
        *,
        label_names=ENGLISH_LABELS,
        model_name=DEFAULT_CHECKPOINT,
        revision=None,
        device="auto",
        seed=42,
        local_files_only=False,
        max_length=256,
        objective="joint",
    ):
        if tuple(label_names) != ENGLISH_LABELS:
            raise ValueError(
                "joint-modernbert requires anger, fear, joy, sadness, surprise"
            )
        if not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        self.objective = resolve_objective(objective)
        self.label_names = tuple(label_names)
        self.model_name = model_name
        self.revision = (
            revision if revision is not None else MODEL_REVISIONS.get(model_name)
        )
        self.device = device
        self.seed = seed
        self.local_files_only = local_files_only
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self.run_dir = None
        self.metadata = {}
        self.positive_class_weights = None
        self.evaluation_loss = None
        self._fitted = False

    @property
    def experiment(self) -> str:
        return experiment_for_objective(self.objective)

    def _build_encoder(self):
        local = Path(self.model_name).is_dir()
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=None if local else self.revision,
            local_files_only=self.local_files_only or local,
        )
        if tokenizer.pad_token_id is None:
            raise ValueError("The checkpoint tokenizer must define a padding token")
        encoder, _ = load_with_portable_attention(
            AutoModel.from_pretrained,
            self.model_name,
            revision=None if local else self.revision,
            local_files_only=self.local_files_only or local,
        )
        model = JointModernBertEncoder(
            encoder, len(self.label_names), objective=self.objective
        )
        return model, tokenizer

    def _loss(self, presence_logits, intensity_logits, presence, intensity, weights):
        losses = []
        if self.objective in {"joint", "presence"}:
            losses.append(
                self.presence_loss_weight
                * nn.functional.binary_cross_entropy_with_logits(
                    presence_logits,
                    presence,
                    pos_weight=weights.to(presence_logits.device),
                    reduction="mean",
                )
            )
        if self.objective in {"joint", "intensity"}:
            losses.append(
                self.intensity_loss_weight
                * nn.functional.cross_entropy(
                    intensity_logits.reshape(-1, 4),
                    intensity.reshape(-1),
                )
            )
        total = losses[0]
        for extra in losses[1:]:
            total = total + extra
        return total

    def _decode(self, presence_logits, intensity_logits):
        presence = None
        intensity = None
        if presence_logits is not None:
            presence = (
                presence_logits.sigmoid().detach().cpu().numpy() >= self.threshold
            ).astype(int)
        if intensity_logits is not None:
            intensity = (
                intensity_logits.reshape(-1, len(self.label_names), 4)
                .argmax(dim=-1)
                .detach()
                .cpu()
                .numpy()
                .astype(int)
            )
        return presence, intensity

    def _evaluate_loader(self, loader, *, device, presence_y, intensity_y):
        self.model.eval()
        loss_sum = 0.0
        presence_batches = []
        intensity_batches = []
        weights = (
            self.positive_class_weights.to(device)
            if self.positive_class_weights is not None
            else torch.ones(len(self.label_names), dtype=torch.float32, device=device)
        )
        with torch.inference_mode():
            for batch in loader:
                batch = {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                presence_logits, intensity_logits = self.model(
                    batch["input_ids"], batch["attention_mask"]
                )
                loss = self._loss(
                    presence_logits,
                    intensity_logits,
                    batch["presence"],
                    batch["intensity"],
                    weights,
                )
                loss_sum += loss.item() * len(batch["input_ids"])
                presence_hat, intensity_hat = self._decode(
                    presence_logits, intensity_logits
                )
                if presence_hat is not None:
                    presence_batches.append(presence_hat)
                if intensity_hat is not None:
                    intensity_batches.append(intensity_hat)

        metrics = {"loss": loss_sum / max(len(presence_y), 1)}
        presence_report = None
        intensity_report = None
        presence_pred = None
        intensity_pred = None
        if presence_batches:
            presence_pred = np.concatenate(presence_batches)
            presence_report = multilabel_diagnostics(
                presence_y, presence_pred, self.label_names
            )
            metrics.update(presence_report["metrics"])
        if intensity_batches:
            intensity_pred = np.concatenate(intensity_batches)
            intensity_report = intensity_diagnostics(
                intensity_y, intensity_pred, self.label_names
            )
            metrics.update(
                {
                    key: value
                    for key, value in intensity_report["metrics"].items()
                    if key not in metrics
                }
            )
        if (
            presence_report is not None
            and intensity_report is not None
            and "macro_f1" in metrics
            and "pearson" in metrics
        ):
            metrics["joint_score"] = joint_score(
                metrics["macro_f1"], metrics["pearson"]
            )
        return {
            "metrics": metrics,
            "presence": presence_report,
            "intensity": intensity_report,
            "presence_predictions": presence_pred,
            "intensity_predictions": intensity_pred,
        }

    def _print_epoch_report(self, evaluation, *, epoch, global_step, monitor, direction):
        metrics = evaluation["metrics"]
        if self.objective in {"joint", "presence"} and evaluation["presence"] is not None:
            heading = f"Development presence metrics - epoch {epoch}"
            if "joint_score" in metrics and "pearson" in metrics:
                heading += (
                    f" (joint_score={metrics['joint_score']:.4f}, "
                    f"pearson={metrics['pearson']:.4f})"
                )
            print(
                format_classification_report(
                    {
                        "metrics": {
                            "loss": metrics["loss"],
                            "macro_f1": metrics["macro_f1"],
                            "micro_f1": metrics["micro_f1"],
                            **{
                                key: metrics[key]
                                for key in metrics
                                if key.startswith(("precision_", "recall_", "f1_"))
                            },
                        },
                        "label_names": list(self.label_names),
                        "support": evaluation["presence"]["support"],
                        "confusion_matrices": evaluation["presence"][
                            "confusion_matrices"
                        ],
                        "epoch": epoch,
                        "global_step": global_step,
                        "monitor": monitor,
                        "direction": direction,
                        "split": "dev",
                    },
                    heading=heading,
                ),
                flush=True,
            )
        if self.objective == "intensity" and evaluation["intensity"] is not None:
            print(
                format_classification_report(
                    {
                        "metrics": {
                            **evaluation["intensity"]["metrics"],
                            "loss": metrics["loss"],
                        },
                        "label_names": list(self.label_names),
                        "support": evaluation["intensity"]["support"],
                        "confusion_matrices": evaluation["intensity"][
                            "confusion_matrices"
                        ],
                        "undefined_correlations": evaluation["intensity"].get(
                            "undefined_correlations", []
                        ),
                        "epoch": epoch,
                        "global_step": global_step,
                        "monitor": monitor,
                        "direction": direction,
                        "split": "dev",
                    },
                    heading=f"Development intensity metrics - epoch {epoch}",
                ),
                flush=True,
            )

    def fit(
        self,
        train_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        *,
        output_dir,
        run_id,
        seed,
        epochs,
        monitor=None,
        data_metadata=None,
    ):
        if not isinstance(train_data, pd.DataFrame) or not isinstance(
            validation_data, pd.DataFrame
        ):
            raise TypeError("Expected already-loaded pandas DataFrames")
        if monitor is None:
            monitor = default_monitor_for_objective(self.objective)
        allowed = MONITORS_BY_OBJECTIVE[self.objective]
        if monitor not in allowed:
            raise ValueError(
                f"monitor {monitor!r} is incompatible with objective "
                f"{self.objective!r}; allowed: {sorted(allowed)}"
            )
        epoch_count = whole_epoch_count(epochs)
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ValueError("run_id must be a simple name, not a path")
        validate_joint_frame(train_data)
        validate_joint_frame(validation_data)
        validate_partition_separation(train_data, validation_data)
        provenance = dict(data_metadata or {})
        json.dumps(provenance, allow_nan=False)

        device = resolve_device(self.device)
        self.seed = seed
        set_seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        run_dir = Path(output_dir) / run_id
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        self.run_dir = run_dir
        training_dir = run_dir / "training"
        training_dir.mkdir()

        self.model, self.tokenizer = self._build_encoder()
        self.model.to(device)
        train_y_p = presence_targets(train_data, self.label_names)
        val_y_p = presence_targets(validation_data, self.label_names)
        val_y_i = intensity_targets(validation_data, self.label_names)
        weights = presence_class_weights(train_y_p)
        self.positive_class_weights = (
            weights if self.objective in {"joint", "presence"} else None
        )

        pad_id = self.tokenizer.pad_token_id
        train_loader = DataLoader(
            _JointDataset(
                train_data,
                self.tokenizer,
                max_length=self.max_length,
                label_names=self.label_names,
            ),
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=lambda batch: _collate(batch, pad_token_id=pad_id),
        )
        validation_loader = DataLoader(
            _JointDataset(
                validation_data,
                self.tokenizer,
                max_length=self.max_length,
                label_names=self.label_names,
            ),
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=lambda batch: _collate(batch, pad_token_id=pad_id),
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=0.0
        )
        parameter_count = sum(
            parameter.numel() for parameter in self.model.parameters()
        )
        heads = {
            "objective": self.objective,
            "presence_loss_weight": self.presence_loss_weight,
            "intensity_loss_weight": self.intensity_loss_weight,
        }
        if self.objective in {"joint", "presence"}:
            heads["presence"] = "sigmoid/BCE"
        if self.objective in {"joint", "intensity"}:
            heads["intensity"] = "4-way CE per emotion"
        self.metadata = {
            "schema_version": 1,
            "experiment": self.experiment,
            "objective": self.objective,
            "track": "joint",
            "language": "eng",
            "model": MODEL_KEY,
            "model_name": self.model_name,
            "model_revision": None
            if Path(self.model_name).is_dir()
            else self.revision,
            "attn_implementation": self.model.encoder.config._attn_implementation,
            "label_names": list(self.label_names),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "seed": seed,
            "parameter_count": int(parameter_count),
            "heads": heads,
            "environment": {
                "python": platform.python_version(),
                "cuda_runtime": torch.version.cuda,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                **{
                    package: version(package)
                    for package in (
                        "torch",
                        "transformers",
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
                "epochs": float(epoch_count),
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "device": device,
                "positive_class_weights": (
                    weights.tolist()
                    if self.positive_class_weights is not None
                    else None
                ),
                "optimizer": "adamw_torch",
                "monitor": monitor,
                "monitor_direction": "minimize" if monitor == "loss" else "maximize",
                "early_stopping_patience": self.early_stopping_patience,
                "early_stopping_min_delta": self.early_stopping_min_delta,
                "max_grad_norm": self.max_grad_norm,
            },
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        history = []
        best_metric = -math.inf if monitor != "loss" else math.inf
        patience_left = self.early_stopping_patience
        stopped_early = False
        global_step = 0
        loss_weights = (
            weights
            if self.positive_class_weights is not None
            else torch.ones(len(self.label_names), dtype=torch.float32)
        )
        for epoch in range(1, epoch_count + 1):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            for group in batched(train_loader, self.gradient_accumulation_steps):
                group_rows = sum(len(batch["input_ids"]) for batch in group)
                for batch in group:
                    batch = {key: value.to(device) for key, value in batch.items()}
                    presence_logits, intensity_logits = self.model(
                        batch["input_ids"], batch["attention_mask"]
                    )
                    loss = self._loss(
                        presence_logits,
                        intensity_logits,
                        batch["presence"],
                        batch["intensity"],
                        loss_weights,
                    )
                    (loss * (len(batch["input_ids"]) / group_rows)).backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            evaluation = self._evaluate_loader(
                validation_loader,
                device=device,
                presence_y=val_y_p,
                intensity_y=val_y_i,
            )
            record = {
                "schema_version": 1,
                "split": "dev",
                "epoch": float(epoch),
                "global_step": int(global_step),
                "monitor": monitor,
                "direction": "minimize" if monitor == "loss" else "maximize",
                "track": "joint",
                "objective": self.objective,
                "threshold": self.threshold,
                "metrics": evaluation["metrics"],
                "label_names": list(self.label_names),
            }
            if evaluation["presence"] is not None:
                record["presence"] = {
                    "metrics": evaluation["presence"]["metrics"],
                    "confusion_matrices": evaluation["presence"]["confusion_matrices"],
                    "support": evaluation["presence"]["support"],
                }
            if evaluation["intensity"] is not None:
                record["intensity"] = {
                    "metrics": evaluation["intensity"]["metrics"],
                    "confusion_matrices": evaluation["intensity"][
                        "confusion_matrices"
                    ],
                    "support": evaluation["intensity"]["support"],
                    "undefined_correlations": evaluation["intensity"].get(
                        "undefined_correlations", []
                    ),
                }
            with (run_dir / "epoch_history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            history.append(record)
            self._print_epoch_report(
                evaluation,
                epoch=epoch,
                global_step=global_step,
                monitor=monitor,
                direction=record["direction"],
            )

            metric_value = record["metrics"][monitor]
            improved = (
                metric_value < best_metric - self.early_stopping_min_delta
                if monitor == "loss"
                else metric_value > best_metric + self.early_stopping_min_delta
            )
            epoch_dir = training_dir / f"checkpoint-{epoch}"
            epoch_dir.mkdir()
            self._write_weights(epoch_dir / "model.pt")
            if improved:
                best_metric = metric_value
                patience_left = self.early_stopping_patience
            else:
                patience_left -= 1
            if patience_left <= 0:
                stopped_early = True
                break

        selected = max(
            history,
            key=lambda item: (
                -item["metrics"][monitor]
                if monitor == "loss"
                else item["metrics"][monitor],
                item["epoch"],
            ),
        )
        best_epoch = int(selected["epoch"])
        best_dir = training_dir / f"checkpoint-{best_epoch}"
        self._load_weights(best_dir / "model.pt", device=device)
        self.model.eval()
        selected_fields = {
            "best_epoch": float(best_epoch),
            "global_step": selected["global_step"],
            f"selected_checkpoint_{monitor}": selected["metrics"][monitor],
            "selected_checkpoint_loss": selected["metrics"]["loss"],
            "best_checkpoint": str(best_dir),
            "epochs_completed": float(len(history)),
            "stopped_early": stopped_early,
            "stopping_reason": "early_stopping" if stopped_early else "epoch_limit",
        }
        if "macro_f1" in selected["metrics"]:
            selected_fields["selected_checkpoint_macro_f1"] = selected["metrics"][
                "macro_f1"
            ]
        if "pearson" in selected["metrics"]:
            selected_fields["selected_checkpoint_pearson"] = selected["metrics"][
                "pearson"
            ]
        if "joint_score" in selected["metrics"]:
            selected_fields["selected_checkpoint_joint_score"] = selected["metrics"][
                "joint_score"
            ]
        self.metadata["training"].update(selected_fields)
        chosen = dict(selected)
        (run_dir / "validation_report.json").write_text(
            json.dumps(chosen, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (run_dir / "metrics.json").write_text(
            json.dumps(
                {f"eval_{key}": value for key, value in chosen["metrics"].items()},
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        self._fitted = True
        self.save(run_dir / "checkpoint")
        (run_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return self

    def _write_weights(self, path: Path):
        torch.save(
            {
                "model": self.model.state_dict(),
                "label_names": list(self.label_names),
                "model_name": self.model_name,
                "revision": self.revision,
                "threshold": self.threshold,
                "max_length": self.max_length,
                "objective": self.objective,
                "positive_class_weights": self.positive_class_weights.tolist()
                if self.positive_class_weights is not None
                else None,
            },
            path,
        )

    def _load_weights(self, path: Path, *, device):
        payload = load_tensor_checkpoint(path)
        if self.model is None:
            self.model, self.tokenizer = self._build_encoder()
        self.model.load_state_dict(payload["model"])
        self.model.to(device)
        if payload.get("positive_class_weights") is not None:
            self.positive_class_weights = torch.tensor(
                payload["positive_class_weights"], dtype=torch.float32
            )
        self.threshold = float(payload.get("threshold", self.threshold))
        self.max_length = int(payload.get("max_length", self.max_length))

    def save(self, checkpoint_dir):
        if not self._fitted or self.model is None or self.tokenizer is None:
            raise RuntimeError("Fit the joint model before saving")
        path = Path(checkpoint_dir)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"Checkpoint directory is not empty: {path}")
        path.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(path / "tokenizer")
        encoder_dir = path / "encoder"
        self.model.encoder.save_pretrained(encoder_dir)
        (encoder_dir / "metadata.json").write_text(
            json.dumps(
                {"track": "joint", "data": {"provenance": {"language": "eng"}}},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self._write_weights(path / "model.pt")
        metadata = {
            "schema_version": 1,
            "experiment": self.experiment,
            "objective": self.objective,
            "model": MODEL_KEY,
            "language": "eng",
            "model_name": self.model_name,
            "model_revision": self.revision,
            "attn_implementation": self.model.encoder.config._attn_implementation,
            "label_names": list(self.label_names),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "positive_class_weights": self.positive_class_weights.tolist()
            if self.positive_class_weights is not None
            else None,
            "presence_columns": presence_columns(self.label_names),
            "intensity_columns": [
                f"{name}_intensity" for name in self.label_names
            ],
        }
        (path / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, checkpoint_dir, *, device="auto"):
        path = Path(checkpoint_dir)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        experiment = metadata.get("experiment")
        if experiment not in {
            "joint-ab",
            "joint-ab-presence",
            "joint-ab-intensity",
        }:
            raise ValueError("Not a joint ModernBERT checkpoint")
        if metadata.get("objective") is None:
            objective = objective_from_experiment(experiment)
        else:
            objective = resolve_objective(metadata["objective"])
            if experiment_for_objective(objective) != experiment and not (
                objective == "joint" and experiment == "joint-ab"
            ):
                raise ValueError(
                    f"Checkpoint objective {objective!r} does not match "
                    f"experiment {experiment!r}"
                )
        classifier = cls(
            label_names=tuple(metadata["label_names"]),
            # Older exports without a source name predate the change to Large.
            model_name=metadata.get("model_name", "answerdotai/ModernBERT-base"),
            revision=metadata.get("model_revision"),
            device=device,
            local_files_only=True,
            max_length=int(metadata.get("max_length", 256)),
            objective=objective,
        )
        resolved = resolve_device(device)
        tokenizer = AutoTokenizer.from_pretrained(
            path / "tokenizer", local_files_only=True
        )
        encoder, _ = load_with_portable_attention(
            AutoModel.from_pretrained,
            path / "encoder",
            local_files_only=True,
            preferred=metadata.get("attn_implementation"),
        )
        classifier.tokenizer = tokenizer
        classifier.model = JointModernBertEncoder(
            encoder, len(classifier.label_names), objective=objective
        )
        classifier._load_weights(path / "model.pt", device=resolved)
        classifier.model.eval()
        classifier._fitted = True
        classifier.metadata = metadata
        return classifier

    def predict(self, data: pd.DataFrame, *, batch_size=None) -> pd.DataFrame:
        if not self._fitted or self.model is None or self.tokenizer is None:
            raise RuntimeError("Fit or load a joint checkpoint first")
        validate_joint_frame(data, allow_empty=True)
        if data.empty:
            empty = data[["id"]].copy()
            for name in self.label_names:
                if self.objective in {"joint", "presence"}:
                    empty[f"{name}_present"] = pd.Series(dtype="int64")
                if self.objective in {"joint", "intensity"}:
                    empty[f"{name}_intensity"] = pd.Series(dtype="int64")
            self.evaluation_loss = 0.0
            return empty
        device = next(self.model.parameters()).device
        loader = DataLoader(
            _JointDataset(
                data,
                self.tokenizer,
                max_length=self.max_length,
                label_names=self.label_names,
            ),
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            collate_fn=lambda batch: _collate(
                batch, pad_token_id=self.tokenizer.pad_token_id
            ),
        )
        evaluation = self._evaluate_loader(
            loader,
            device=device,
            presence_y=presence_targets(data, self.label_names),
            intensity_y=intensity_targets(data, self.label_names),
        )
        self.evaluation_loss = float(evaluation["metrics"]["loss"])
        result = data[["id"]].copy()
        for index, name in enumerate(self.label_names):
            if evaluation["presence_predictions"] is not None:
                result[f"{name}_present"] = evaluation["presence_predictions"][
                    :, index
                ]
            if evaluation["intensity_predictions"] is not None:
                result[f"{name}_intensity"] = evaluation["intensity_predictions"][
                    :, index
                ]
        return result
