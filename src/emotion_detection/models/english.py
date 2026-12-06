"""Registration for English Track A/B experiment models.

Importing this module does not load weights or prepared data. A factory receives
already loaded data and must not download or prepare datasets itself.
"""

import re

DEFAULT_EARLY_STOPPING_PATIENCE = 3
DEFAULT_EARLY_STOPPING_MIN_DELTA = 0.001

_FACTORIES = {}
_TRACKS = {}


def apply_training_overrides(model, options):
    """Apply explicit recipe overrides to a new built-in English classifier."""
    for name in (
        "learning_rate",
        "batch_size",
        "threshold",
        "early_stopping_patience",
        "early_stopping_min_delta",
    ):
        value = getattr(options, name)
        if value is not None:
            setattr(model, name, value)
    if options.no_early_stopping:
        model.early_stopping_patience = None
        model.early_stopping_min_delta = 0.0
    return model


def available_english_models():
    """Return registered model names in sorted order."""
    return tuple(sorted(_FACTORIES))


def register_english_model(name, factory, *, tracks=("a", "b")):
    """Register a factory(options, dataset) -> model. Names are stable identifiers."""
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
        raise ValueError("Model name must be a lowercase identifier")
    if not callable(factory):
        raise ValueError("Model factory must be callable")  # noqa: TRY004
    if name in _FACTORIES:
        raise ValueError(f"English model {name!r} is already registered")
    allowed = tuple(tracks)
    if not allowed or any(track not in {"a", "b"} for track in allowed):
        raise ValueError("tracks must be a nonempty subset of ('a', 'b')")
    if len(set(allowed)) != len(allowed):
        raise ValueError("tracks must not contain duplicates")
    _FACTORIES[name] = factory
    _TRACKS[name] = allowed
    return factory


def unregister_english_model(name):
    """Remove one registration. Used by tests so the process registry stays empty."""
    _FACTORIES.pop(name, None)
    _TRACKS.pop(name, None)


def require_english_model(name):
    """Fail before data preparation when the requested model is not registered."""
    if name not in _FACTORIES:
        known = ", ".join(available_english_models()) or "none"
        raise ValueError(
            f"Unknown English experiment model {name!r}. Registered models: {known}"
        )


def supported_english_tracks(name):
    """Return the English tracks a registered model may train."""
    require_english_model(name)
    return _TRACKS[name]


def create_english_model(name, options, dataset):
    """Construct a model. The factory must not load weights until fit."""
    require_english_model(name)
    return _FACTORIES[name](options, dataset)


def load_english_checkpoint(model_name, checkpoint_dir, *, device):
    """Load a built-in English experiment model from its local export."""
    if model_name == "modernbert":
        from emotion_detection.models.modernbert import ModernBertTrackA

        return ModernBertTrackA.load(checkpoint_dir, device=device)
    if model_name == "bilstm":
        from emotion_detection.models.bilstm import BiLstmTrackA

        return BiLstmTrackA.load(checkpoint_dir, device=device)
    raise ValueError(
        f"No checkpoint loader is registered for English model {model_name!r}"
    )
