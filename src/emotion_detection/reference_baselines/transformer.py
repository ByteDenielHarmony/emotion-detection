"""Shared checkpoint initialization and a task-aware Hugging Face trainer."""

from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    ModernBertConfig,
    Trainer,
    set_seed,
)

DEFAULT_MODEL_NAME = "FacebookAI/xlm-roberta-large"
DEFAULT_MODERNBERT_NAME = "answerdotai/ModernBERT-large"
# Pin known starting points; other checkpoints resolve and record their Hub SHA.
MODEL_REVISIONS = {
    DEFAULT_MODEL_NAME: "c23d21b0620b635a76227c604d44e43a9f0ee389",
    "FacebookAI/xlm-roberta-base": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
    "answerdotai/ModernBERT-base": "8949b909ec900327062f0ebf497f51aef5e6f0c8",
    DEFAULT_MODERNBERT_NAME: "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13",
}


def resolve_device(device: str) -> str:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def resolve_precision(precision: str, device: str) -> str:
    if precision not in {"auto", "no", "fp16", "bf16"}:
        raise ValueError("mixed_precision must be 'auto', 'no', 'fp16', or 'bf16'")
    if precision == "auto":
        if device == "cpu":
            return "no"
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if precision != "no" and device != "cuda":
        raise ValueError("This baseline enables mixed precision on CUDA only")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("The CUDA device does not support BF16")
    return precision


def load_tensor_checkpoint(path):
    """Read project checkpoints containing only tensors and primitive metadata."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except UnpicklingError as error:
        raise ValueError(f"Unsupported tensor checkpoint: {path}") from error


def load_with_portable_attention(load, model_name, *, preferred="sdpa", **kwargs):
    """Load a model with a Transformers attention backend that works on CPU."""
    backends = ("eager", "sdpa") if preferred == "eager" else ("sdpa", "eager")
    errors = []
    for backend in backends:
        try:
            return load(model_name, attn_implementation=backend, **kwargs), backend
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            errors.append(f"{backend}: {error}")
    raise RuntimeError(
        "Could not load model with portable attention: " + " | ".join(errors)
    )


def load_sequence_classifier(
    model_name,
    label_names,
    *,
    revision=None,
    seed=42,
    local_files_only=False,
    problem_type="multi_label_classification",
    attn_implementation=None,
):
    """Initialize a model with explicit output metadata, independent of size.

    Future intensity heads can supply expanded output names and problem_type=None
    while providing their own objective, without changing checkpoint loading.
    attn_implementation selects a portable attention kernel when the checkpoint
    supports it; None leaves the Transformers default unchanged.
    """
    set_seed(seed)
    is_local = Path(model_name).is_dir()
    revision = None if is_local else revision or MODEL_REVISIONS.get(model_name)
    config = AutoConfig.from_pretrained(
        model_name, revision=revision, local_files_only=local_files_only
    )
    resolved_revision = getattr(config, "_commit_hash", None) or revision
    config.num_labels = len(label_names)
    config.id2label = dict(enumerate(label_names))
    config.label2id = {label: index for index, label in enumerate(label_names)}
    config.problem_type = problem_type
    new_modernbert_head = isinstance(config, ModernBertConfig) and (
        "ModernBertForSequenceClassification" not in (config.architectures or ())
    )
    if new_modernbert_head:
        # Match RoBERTa's first-token pooling and projection using the native
        # ModernBERT head, which retains LayerNorm and saves as a standard model.
        config.classifier_pooling = "cls"
        config.classifier_activation = "tanh"
        config.classifier_bias = True
        config.classifier_dropout = 0.1
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=resolved_revision,
        use_fast=True,
        local_files_only=local_files_only,
    )
    if new_modernbert_head:
        # The classifier reads position zero, which must not be a padding token.
        tokenizer.padding_side = "right"
    load_kwargs = {
        "config": config,
        "revision": resolved_revision,
        "local_files_only": local_files_only,
        "ignore_mismatched_sizes": True,
    }
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        **load_kwargs,
    )
    return model, tokenizer, resolved_revision


def positive_class_weights(labels):
    """Match upstream neg/pos weighting; use 1 when a class has no positives."""
    labels = np.asarray(labels)
    positives = labels.sum(axis=0)
    weights = np.divide(
        len(labels) - positives,
        positives,
        out=np.ones_like(positives, dtype=np.float32),
        where=positives != 0,
    )
    return torch.tensor(weights, dtype=torch.float32)


class ReferenceTrainer(Trainer):
    """Delegate objectives to strategies; retain weighted BCE for legacy callers."""

    def __init__(self, *args, pos_weights, task=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weights = pos_weights
        self.task = task
        # The loss below is a mean, not normalized by num_items_in_batch. Let
        # Trainer apply its usual gradient-accumulation scaling.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        if self.task is not None:
            loss = self.task.loss(outputs.logits, labels, self.pos_weights)
            return (loss, outputs) if return_outputs else loss
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            outputs.logits.float(),
            labels.float(),
            pos_weight=self.pos_weights.to(outputs.logits.device),
        )
        return (loss, outputs) if return_outputs else loss


# Compatibility seam retained for existing integrations and checkpoint tests.
WeightedMultilabelTrainer = ReferenceTrainer
