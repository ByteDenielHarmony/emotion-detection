"""Lightweight argparse entry point; importing this module never loads a model."""

import argparse
import json
import math
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _common_options(parser, *, defaults=False):
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd() if defaults else argparse.SUPPRESS,
        help="Project/data root (default: current directory)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False if defaults else argparse.SUPPRESS,
        help="Show a traceback on application errors",
    )


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return number


def _nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def _reference_selection(parser, *, training=False):
    parser.add_argument(
        "--track",
        default="all" if training else "a",
        help="Reference track: all (default, runs A/B/C sequentially), a, b, or c"
        if training
        else "Reference track (a, b or c)",
    )
    parser.add_argument(
        "--language",
        default="eng",
        help="Registered language code (default eng; see: emotion data languages)",
    )
    parser.add_argument(
        "--release",
        help="Pinned dataset release (default: registered official release)",
    )
    parser.add_argument(
        "--protocol",
        help="Track C source-selection protocol (default: task-paper-family-v1)",
    )


def _training_controls(parser, *, reference=False):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--epochs",
        type=_positive_float,
        default=2,
        help="Training epochs (default: %(default)s)",
    )
    parser.add_argument(
        "--learning-rate",
        type=_positive_float,
        default=1e-5 if reference else None,
        help="Learning rate (defaults to the model's recipe)",
    )
    parser.add_argument(
        "--monitor",
        choices=("auto", "macro_f1", "pearson", "loss"),
        default="auto",
        help="Selection/stopping metric (auto: A/C macro-F1, B Pearson)",
    )
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument(
        "--early-stopping-patience",
        type=_positive_int,
        help="Stop after this many non-improving epochs"
        + (" (disabled by default)" if reference else " (default: 3)"),
    )
    stopping.add_argument(
        "--no-early-stopping", action="store_true", help="Train to the epoch limit"
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=_nonnegative_float,
        default=0.0 if reference else None,
        help="Minimum improvement to reset patience; requires early stopping",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=2 if reference else None,
        help="Per-device batch size (defaults to the model's recipe)",
    )
    parser.add_argument(
        "--max-length",
        type=_positive_int,
        default=256,
        help="Maximum input tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: %(default)s)"
    )
    parser.add_argument(
        "--threshold", type=float, help="A/C emotion probability threshold (default 0.5)"
    )
    parser.add_argument(
        "--run-id", help="Nonexisting run name; otherwise generate a unique ID"
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Forbid model/tokenizer downloads; independent of dataset preparation",
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Explicitly acquire and prepare the selected dataset before training",
    )
    parser.add_argument(
        "--non-interactive", action="store_true", help="Never prompt during --prepare-data"
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Skip final held-out test evaluation after the best checkpoint is saved",
    )


def _enrichment_options(parser):
    enrichment = parser.add_mutually_exclusive_group()
    enrichment.add_argument(
        "--enriched-data",
        type=Path,
        help="Append prepared Webis additions to training (English Track A only)",
    )
    enrichment.add_argument(
        "--enrichment",
        choices=("goemotions",),
        help="Use prepared GoEmotions enrichment for English Track A training",
    )
    parser.add_argument(
        "--enrichment-max-examples",
        type=_positive_int,
        default=4000,
        help="GoEmotions subset size when preparing enrichment (default: %(default)s)",
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="emotion", description="Emotion detection experiment tools"
    )
    _common_options(parser, defaults=True)
    try:
        application_version = version("emotion-detection")
    except PackageNotFoundError:
        application_version = "development"
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {application_version}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser(
        "doctor", help="Inspect package versions and compute devices"
    )
    _common_options(doctor)
    doctor.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    doctor.set_defaults(handler=_doctor)

    data = commands.add_parser(
        "data", help="Dataset acquisition, preparation, and readiness"
    )
    _common_options(data)
    data_commands = data.add_subparsers(dest="data_command", required=True)
    languages = data_commands.add_parser(
        "languages", help="List registered reference languages without downloading data"
    )
    _common_options(languages)
    languages.add_argument(
        "--track",
        default="a",
        help="Reference track (a, b or c; C lists targets, sun needs another source protocol)",
    )
    languages.add_argument("--release", help="Registered pinned dataset release")
    languages.set_defaults(handler=_list_languages)

    download = data_commands.add_parser(
        "download", help="Check storage, download raw datasets, and extract Webis"
    )
    _common_options(download)
    download.add_argument(
        "--dataset",
        choices=("all", "semeval", "goemotions", "webis"),
        default="all",
        help="Raw dataset to download (default: all three)",
    )
    download.add_argument(
        "--non-interactive",
        action="store_true",
        help="Never prompt for manual recovery",
    )
    download.set_defaults(handler=_download_data)

    prepare = data_commands.add_parser(
        "prepare", help="Download, verify, and prepare datasets"
    )
    _common_options(prepare)
    prepare.add_argument(
        "--dataset",
        choices=("reference", "joint", "goemotions"),
        default="reference",
    )
    prepare.add_argument(
        "--track",
        help="Reference track: a (default), b, c, or all (A/B/C sequentially for one language); not applicable to joint data",
    )
    prepare.add_argument(
        "--language", help="Reference language (default eng); joint data is English"
    )
    prepare.add_argument(
        "--release", help="Pinned reference release; not applicable to joint data"
    )
    prepare.add_argument(
        "--protocol",
        help="Track C source-selection protocol (default: task-paper-family-v1)",
    )
    prepare.add_argument(
        "--non-interactive",
        action="store_true",
        help="Never prompt for manual recovery",
    )
    prepare.add_argument(
        "--max-examples",
        type=_positive_int,
        default=4000,
        help="GoEmotions subset size after mapping/leakage filters (default: %(default)s)",
    )
    prepare.add_argument(
        "--seed",
        type=int,
        default=42,
        help="GoEmotions subsample seed (default: %(default)s)",
    )
    prepare.set_defaults(handler=_prepare_data)

    check = data_commands.add_parser(
        "check", help="Read-only reference dataset readiness checks"
    )
    _common_options(check)
    check.add_argument("--dataset", choices=("reference",), default="reference")
    _reference_selection(check)
    check.set_defaults(handler=_check_data)

    train = commands.add_parser("train", help="Run model training")
    _common_options(train)
    training_commands = train.add_subparsers(dest="training_command", required=True)
    reference = training_commands.add_parser(
        "reference", help="Train reference models (default: A, B, then C)"
    )
    _common_options(reference)
    _reference_selection(reference, training=True)
    reference.add_argument(
        "--model-name",
        help="Hub model ID or local path (default: FacebookAI/xlm-roberta-large)",
    )
    reference.add_argument(
        "--revision", help="Pretrained model revision; overrides known checkpoint pins"
    )
    _training_controls(reference, reference=True)
    _enrichment_options(reference)
    reference.add_argument(
        "--gradient-accumulation-steps",
        type=_positive_int,
        default=4,
        help="Microbatches per optimizer update (default: %(default)s)",
    )
    reference.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recompute activations to reduce VRAM (enabled by default)",
    )
    reference.add_argument(
        "--mixed-precision",
        choices=("auto", "no", "bf16", "fp16"),
        default="auto",
        help="Automatic CUDA BF16/FP16 or CPU FP32 by default",
    )
    reference.set_defaults(handler=_train_reference)

    english = training_commands.add_parser(
        "english",
        help="Train a registered English A/B model on prepared reference data",
    )
    _common_options(english)
    english.add_argument(
        "--track",
        choices=("all", "a", "b"),
        default="all",
        help="English track: all (default, A then B), a, or b",
    )
    english.add_argument(
        "--model",
        required=True,
        help="Registered English experiment model name",
    )
    english.add_argument(
        "--bilstm-tokenizer",
        choices=("regex", "modernbert"),
        help="BiLSTM input tokenizer (default: regex)",
    )
    english.add_argument(
        "--release",
        help="Pinned reference release (default: registered official release)",
    )
    _training_controls(english)
    _enrichment_options(english)
    english.set_defaults(handler=_train_english)

    joint = training_commands.add_parser(
        "joint",
        help=(
            "Train joint or single-head English ModernBERT on prepared A+B data "
            "(objectives: joint, presence, intensity)"
        ),
    )
    _common_options(joint)
    joint.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    joint.add_argument(
        "--objective",
        choices=("joint", "presence", "intensity"),
        default="joint",
        help=(
            "Training objective on joint frames: joint (default), presence-only, "
            "or intensity-only"
        ),
    )
    joint.add_argument(
        "--epochs",
        type=_positive_float,
        default=2,
        help="Whole training epochs (default: %(default)s)",
    )
    joint.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: %(default)s)"
    )
    joint.add_argument(
        "--run-id", help="Nonexisting run name; otherwise generate a unique ID"
    )
    joint.add_argument(
        "--monitor",
        choices=("joint_score", "macro_f1", "pearson", "loss"),
        help=(
            "Development checkpoint monitor (defaults: joint_score / macro_f1 / "
            "pearson by objective)"
        ),
    )
    joint.add_argument(
        "--skip-test",
        action="store_true",
        help="Skip final held-out test evaluation after the best checkpoint is saved",
    )
    joint.set_defaults(handler=_train_joint)

    evaluate = commands.add_parser(
        "evaluate",
        help="One-shot held-out evaluation of an already selected checkpoint",
    )
    _common_options(evaluate)
    evaluate_commands = evaluate.add_subparsers(dest="evaluate_command", required=True)
    evaluate_english = evaluate_commands.add_parser(
        "english",
        help="Score a saved English run's exported checkpoint on prepared test data once",
    )
    _common_options(evaluate_english)
    evaluate_english.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Existing English run directory with checkpoint/ and validation_report.json",
    )
    evaluate_english.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    evaluate_english.add_argument(
        "--release",
        help="Pinned reference release (default: release recorded in the run metadata)",
    )
    evaluate_english.set_defaults(handler=_evaluate_english)
    evaluate_ensemble = evaluate_commands.add_parser(
        "ensemble",
        help="Score a saved English probability-ensemble run on prepared test data once",
    )
    _common_options(evaluate_ensemble)
    evaluate_ensemble.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Existing english-ensemble run directory",
    )
    evaluate_ensemble.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    evaluate_ensemble.add_argument(
        "--release",
        help="Pinned reference release (default: release recorded in the run metadata)",
    )
    evaluate_ensemble.set_defaults(handler=_evaluate_ensemble)
    evaluate_joint = evaluate_commands.add_parser(
        "joint",
        help=(
            "Score a saved joint/presence/intensity run on prepared joint test data once"
        ),
    )
    _common_options(evaluate_joint)
    evaluate_joint.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Existing joint-ab / joint-ab-presence / joint-ab-intensity run directory",
    )
    evaluate_joint.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    evaluate_joint.set_defaults(handler=_evaluate_joint)

    ensemble = commands.add_parser(
        "ensemble",
        help="Build and evaluate probability ensembles for English Track A",
    )
    _common_options(ensemble)
    ensemble_commands = ensemble.add_subparsers(dest="ensemble_command", required=True)
    ensemble_english = ensemble_commands.add_parser(
        "english",
        help="Average member sigmoid probabilities and select a threshold on development data",
    )
    _common_options(ensemble_english)
    modernbert_input = ensemble_english.add_mutually_exclusive_group(required=True)
    modernbert_input.add_argument(
        "--modernbert-run",
        type=Path,
        help="ModernBERT English run directory containing checkpoint/",
    )
    modernbert_input.add_argument(
        "--modernbert-checkpoint",
        type=Path,
        help="Exported ModernBERT checkpoint directory for a fixed three-model ensemble",
    )
    bilstm_input = ensemble_english.add_mutually_exclusive_group(required=True)
    bilstm_input.add_argument(
        "--bilstm-run",
        type=Path,
        help="BiLSTM English run directory containing checkpoint/",
    )
    bilstm_input.add_argument(
        "--bilstm-checkpoint",
        type=Path,
        help="Exported BiLSTM checkpoint directory for a fixed three-model ensemble",
    )
    ensemble_english.add_argument(
        "--xlm-roberta-checkpoint",
        type=Path,
        help=(
            "Exported English Track A XLM-RoBERTa checkpoint directory. "
            "Required with --modernbert-checkpoint and --bilstm-checkpoint."
        ),
    )
    ensemble_english.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="Score development data only (default), or also score test once after selection",
    )
    ensemble_english.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    ensemble_english.add_argument(
        "--release",
        help="Pinned reference release (default: registered official release)",
    )
    ensemble_english.add_argument(
        "--run-id", help="Nonexisting run name; otherwise generate a unique ID"
    )
    ensemble_english.add_argument(
        "--probabilities-dir",
        type=Path,
        help=(
            "Optional directory of {member}_dev.csv sigmoid tables and provenance "
            "sidecars; caches without verified checkpoints are development-only"
        ),
    )
    ensemble_english.set_defaults(handler=_ensemble_english)

    report = commands.add_parser("report", help="Read saved run artifacts")
    _common_options(report)
    report_commands = report.add_subparsers(dest="report_command", required=True)
    reference_report = report_commands.add_parser(
        "reference", help="Plot figures from a saved reference suite"
    )
    _common_options(reference_report)
    reference_report.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Existing reference suite directory (reads artifacts only)",
    )
    reference_report.add_argument(
        "--output-dir",
        type=Path,
        help="Figure directory (default: reports/figures/<run-id>)",
    )
    reference_report.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing figure files",
    )
    reference_report.set_defaults(handler=_report_reference)
    joint_report = report_commands.add_parser(
        "joint",
        help=(
            "Compare a joint ModernBERT run with separate presence and intensity runs "
            "on the same prepared joint development data"
        ),
    )
    _common_options(joint_report)
    joint_report.add_argument(
        "--joint-run",
        type=Path,
        required=True,
        help="Saved joint-objective run directory",
    )
    joint_report.add_argument(
        "--presence-run",
        type=Path,
        required=True,
        help="Saved presence-only run directory",
    )
    joint_report.add_argument(
        "--intensity-run",
        type=Path,
        required=True,
        help="Saved intensity-only run directory",
    )
    joint_report.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    joint_report.add_argument(
        "--run-id", help="Nonexisting comparison run name; otherwise generate a unique ID"
    )
    joint_report.set_defaults(handler=_report_joint)
    return parser


def _print_dataset(data):
    roles = (
        ("train", "source_dev", "target_dev", "test")
        if data.metadata["track"] == "c"
        else ("train", "dev", "test")
    )
    for split in roles:
        counts = data.metadata["split_counts"][split]
        print(
            f"{split}: {counts['input_rows']} source rows -> {len(getattr(data, split))} prepared rows"
        )
    print(f"Labels: {', '.join(data.label_names)}")
    print(f"Release: {data.metadata['release']}")
    print(f"Preparation variant: {data.metadata['preparation_variant']}")
    if data.metadata["track"] == "c":
        print(f"Protocol: {data.metadata['protocol']}")
        print(f"Source languages: {', '.join(data.metadata['source_languages'])}")
        print("Unknown labels retain nullable values and known_<emotion> masks")


def _doctor(args):
    from emotion_detection.diagnostics import inspect_environment

    print(json.dumps(inspect_environment(args.device), indent=2))
    return 0


def _list_languages(args):
    from emotion_detection.datasets import available_reference_languages
    from emotion_detection.datasets.sources import DEFAULT_RELEASE

    print(
        " ".join(
            available_reference_languages(args.track, args.release or DEFAULT_RELEASE)
        )
    )
    return 0


def _download_data(args):
    from emotion_detection.datasets.acquisition import AcquisitionError
    from emotion_detection.datasets.download import download_datasets

    root = args.project_root.resolve()
    try:
        download_datasets(
            args.dataset,
            project_root=root,
            interactive=False if args.non_interactive else None,
        )
    except AcquisitionError as error:
        raise RuntimeError(str(error)) from error
    print(f"Raw dataset downloads verified in {root / 'data/raw'}")
    return 0


def _prepare_data(args):
    root = args.project_root.resolve()
    if args.dataset == "joint":
        if (
            args.track is not None
            or args.protocol is not None
            or args.release is not None
            or args.language not in (None, "eng")
        ):
            raise ValueError(
                "Joint preparation is English A+B; --track, --release and --protocol are reference-only"
            )
        from emotion_detection.datasets.prepare import main as prepare_joint

        arguments = [
            "--raw-dir",
            str(root / "data/raw"),
            "--output-dir",
            str(root / "data/processed"),
            "--analysis-dir",
            str(root / "output/analysis/data_preparation"),
        ]
        if args.non_interactive:
            arguments.append("--non-interactive")
        return prepare_joint(arguments)

    from emotion_detection.datasets.acquisition import AcquisitionError
    from emotion_detection.datasets.sources import DEFAULT_RELEASE

    if args.dataset == "goemotions":
        if args.track not in (None, "a") or args.protocol is not None:
            raise ValueError(
                "GoEmotions enrichment is English Track A only; omit --track/--protocol"
            )
        if args.language not in (None, "eng"):
            raise ValueError("GoEmotions enrichment is English-only")
        from emotion_detection.datasets import prepare_goemotions_enrichment

        try:
            data = prepare_goemotions_enrichment(
                project_root=root,
                release=args.release or DEFAULT_RELEASE,
                max_examples=args.max_examples,
                seed=args.seed,
                interactive=False if args.non_interactive else None,
            )
        except AcquisitionError as error:
            raise RuntimeError(str(error)) from error
        print(
            "Prepared GoEmotions-enriched English Track A training data "
            f"({data.metadata['selection']['enriched_train_rows']} train rows; "
            f"dev/test unchanged)"
        )
        print(f"Processed: {root / 'data/processed/goemotions_enrichment/eng_track_a'}")
        return 0

    from emotion_detection.datasets import (
        iter_prepare_reference_datasets,
        prepare_reference_dataset,
    )
    try:
        options = {
            "language": args.language or "eng",
            "release": args.release or DEFAULT_RELEASE,
            "project_root": root,
            "interactive": False if args.non_interactive else None,
            **({"protocol": args.protocol} if args.protocol is not None else {}),
        }
        datasets = (
            iter_prepare_reference_datasets(**options)
            if args.track == "all"
            else (prepare_reference_dataset(track=args.track or "a", **options),)
        )
        for data in datasets:
            if args.track == "all":
                print(f"Prepared reference Track {data.metadata['track'].upper()}")
            _print_dataset(data)
    except AcquisitionError as error:
        raise RuntimeError(str(error)) from error
    if args.track == "all":
        print(f"Preparation completed: A, B, C for {options['language']}; no training started")
    return 0


def _check_data(args):
    from emotion_detection.datasets import load_prepared_reference_dataset
    from emotion_detection.datasets.sources import DEFAULT_RELEASE

    data = load_prepared_reference_dataset(
        track=args.track,
        language=args.language,
        release=args.release or DEFAULT_RELEASE,
        project_root=args.project_root,
        **({"protocol": args.protocol} if args.protocol is not None else {}),
    )
    _print_dataset(data)
    print(
        "Ready: source manifest, fingerprints, label masks, and source/target separation verified"
        if args.track == "c"
        else "Ready: source manifest, fingerprints, schemas, and split separation verified"
    )
    return 0


def _train_reference(args):
    from emotion_detection.datasets.sources import DEFAULT_RELEASE
    from emotion_detection.experiments.reference import (
        ReferenceTrainingOptions,
        train_reference,
    )

    keys = (
        "project_root",
        "track",
        "language",
        "model_name",
        "revision",
        "device",
        "epochs",
        "learning_rate",
        "monitor",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "batch_size",
        "gradient_accumulation_steps",
        "gradient_checkpointing",
        "mixed_precision",
        "max_length",
        "seed",
        "threshold",
        "run_id",
        "local_files_only",
        "prepare_data",
        "enriched_data",
        "enrichment",
        "enrichment_max_examples",
        "non_interactive",
        "skip_test",
        "protocol",
    )
    options = ReferenceTrainingOptions(
        **{key: getattr(args, key) for key in keys},
        release=args.release or DEFAULT_RELEASE,
    )
    run = train_reference(options)
    if args.track == "all":
        print(f"Suite: {run}")
        print(f"Summary: {run / 'summary.json'}")
        for track in ("a", "b", "c"):
            print(f"Track {track.upper()} checkpoint: {run / track / 'checkpoint'}")
        if args.skip_test:
            print("Final test evaluation skipped (--skip-test)")
        else:
            print("Final test artifacts are saved separately under each track's run")
        return 0
    print(f"Run: {run}")
    print(f"Best validation checkpoint: {run / 'checkpoint'}")
    if args.skip_test:
        print("Final test evaluation skipped (--skip-test)")
    else:
        print(f"Final test metrics: {run / 'test_metrics.json'}")
        print(f"Final test report: {run / 'test_report.json'}")
        print(f"Final test predictions: {run / 'test_predictions.csv'}")
    return 0


def _train_joint(args):
    from emotion_detection.experiments.joint import JointTrainingOptions, train_joint

    run = train_joint(
        JointTrainingOptions(
            project_root=args.project_root,
            device=args.device,
            epochs=args.epochs,
            seed=args.seed,
            run_id=args.run_id,
            skip_test=args.skip_test,
            monitor=args.monitor,
            objective=args.objective,
        )
    )
    print(f"Run: {run}")
    print(f"Best validation checkpoint: {run / 'checkpoint'}")
    if args.skip_test:
        print("Final test evaluation skipped (--skip-test)")
    else:
        print(f"Final test metrics: {run / 'test_metrics.json'}")
    return 0


def _train_english(args):
    from emotion_detection.datasets.sources import DEFAULT_RELEASE
    from emotion_detection.experiments.english import (
        EnglishTrainingOptions,
        train_english,
    )
    from emotion_detection.models.bilstm import ensure_bilstm_registered
    from emotion_detection.models.modernbert import ensure_modernbert_registered

    ensure_modernbert_registered()
    ensure_bilstm_registered()
    options = EnglishTrainingOptions(
        project_root=args.project_root,
        track=args.track,
        model=args.model,
        release=args.release or DEFAULT_RELEASE,
        device=args.device,
        epochs=args.epochs,
        seed=args.seed,
        run_id=args.run_id,
        prepare_data=args.prepare_data,
        non_interactive=args.non_interactive,
        skip_test=args.skip_test,
        enrichment=args.enrichment,
        enrichment_max_examples=args.enrichment_max_examples,
        bilstm_tokenizer=args.bilstm_tokenizer,
        enriched_data=args.enriched_data,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_length=args.max_length,
        threshold=args.threshold,
        local_files_only=args.local_files_only,
        monitor=args.monitor,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        no_early_stopping=args.no_early_stopping,
    )
    run = train_english(options)
    if args.track == "all":
        print(f"Suite: {run}")
        print(f"Summary: {run / 'summary.json'}")
        for track in ("a", "b"):
            print(f"Track {track.upper()} checkpoint: {run / track / 'checkpoint'}")
        if args.skip_test:
            print("Final test evaluation skipped (--skip-test)")
        else:
            print("Final test artifacts are saved separately under each track's run")
        return 0
    print(f"Run: {run}")
    print(f"Best validation checkpoint: {run / 'checkpoint'}")
    if args.skip_test:
        print("Final test evaluation skipped (--skip-test)")
    else:
        print(f"Final test metrics: {run / 'test_metrics.json'}")
        print(f"Final test report: {run / 'test_report.json'}")
        print(f"Final test predictions: {run / 'test_predictions.csv'}")
    return 0


def _evaluate_english(args):
    from emotion_detection.experiments.english import evaluate_english_run

    report = evaluate_english_run(
        args.run_dir,
        project_root=args.project_root,
        device=args.device,
        release=args.release,
    )
    run = Path(args.run_dir)
    if not run.is_absolute():
        run = args.project_root / run
    print(f"Run: {run.resolve()}")
    print(f"Final test metrics: {run.resolve() / 'test_metrics.json'}")
    print(f"Final test report: {run.resolve() / 'test_report.json'}")
    print(f"Final test predictions: {run.resolve() / 'test_predictions.csv'}")
    metrics = report["metrics"]
    if "macro_f1" in metrics:
        print(f"Held-out macro-F1: {metrics['macro_f1']:.4f}")
    elif "pearson" in metrics:
        print(f"Held-out mean Pearson: {metrics['pearson']:.4f}")
    return 0


def _evaluate_ensemble(args):
    from emotion_detection.experiments.ensemble import evaluate_english_ensemble

    report = evaluate_english_ensemble(
        args.run_dir,
        project_root=args.project_root,
        device=args.device,
        release=args.release,
    )
    run = Path(args.run_dir)
    if not run.is_absolute():
        run = args.project_root / run
    print(f"Run: {run.resolve()}")
    print(f"Final test metrics: {run.resolve() / 'test_metrics.json'}")
    print(f"Final test report: {run.resolve() / 'test_report.json'}")
    print(f"Final test comparison: {run.resolve() / 'test_comparison.json'}")
    print(f"Final test predictions: {run.resolve() / 'test_predictions.csv'}")
    print(f"Held-out macro-F1: {report['metrics']['macro_f1']:.4f}")
    return 0


def _evaluate_joint(args):
    from emotion_detection.experiments.joint import evaluate_joint_run

    report = evaluate_joint_run(
        args.run_dir,
        project_root=args.project_root,
        device=args.device,
    )
    run = Path(args.run_dir)
    if not run.is_absolute():
        run = args.project_root / run
    print(f"Run: {run.resolve()}")
    print(f"Final test metrics: {run.resolve() / 'test_metrics.json'}")
    print(f"Final test report: {run.resolve() / 'test_report.json'}")
    print(f"Final test predictions: {run.resolve() / 'test_predictions.csv'}")
    metrics = report["metrics"]
    if "joint_score" in metrics:
        print(f"Held-out joint_score: {metrics['joint_score']:.4f}")
    if "macro_f1" in metrics:
        print(f"Held-out macro-F1: {metrics['macro_f1']:.4f}")
    if "pearson" in metrics:
        print(f"Held-out mean Pearson: {metrics['pearson']:.4f}")
    return 0


def _report_joint(args):
    from emotion_detection.experiments.joint import (
        JointCompareOptions,
        compare_joint_separate,
    )

    out = compare_joint_separate(
        JointCompareOptions(
            project_root=args.project_root,
            joint_run=args.joint_run,
            presence_run=args.presence_run,
            intensity_run=args.intensity_run,
            device=args.device,
            run_id=args.run_id,
        )
    )
    print(f"Comparison run: {out}")
    print(f"Comparison report: {out / 'comparison.json'}")
    return 0


def _ensemble_english(args):
    from emotion_detection.datasets.sources import DEFAULT_RELEASE
    from emotion_detection.experiments.ensemble import (
        EnglishEnsembleOptions,
        run_english_ensemble,
    )

    run = run_english_ensemble(
        EnglishEnsembleOptions(
            project_root=args.project_root,
            modernbert_run=args.modernbert_run,
            bilstm_run=args.bilstm_run,
            xlm_roberta_checkpoint=args.xlm_roberta_checkpoint,
            modernbert_checkpoint=args.modernbert_checkpoint,
            bilstm_checkpoint=args.bilstm_checkpoint,
            split=args.split,
            device=args.device,
            release=args.release or DEFAULT_RELEASE,
            run_id=args.run_id,
            probabilities_dir=args.probabilities_dir,
        )
    )
    print(f"Suite: {run}")
    print(f"Comparison: {run / 'comparison.json'}")
    print(f"Anger error overlap: {run / 'error_overlap_anger.json'}")
    print(f"Selected development report: {run / 'validation_report.json'}")
    if args.split == "test":
        print(f"Held-out test report: {run / 'test_report.json'}")
        print(f"Held-out test comparison: {run / 'test_comparison.json'}")
    else:
        print("Held-out test evaluation was not run")
    return 0


def _report_reference(args):
    from emotion_detection.evaluation.reference_figures import write_reference_figures

    run_dir = args.run_dir
    if args.output_dir is None:
        output_dir = args.project_root / "reports" / "figures" / run_dir.name
    else:
        output_dir = args.output_dir
    written = write_reference_figures(run_dir, output_dir, overwrite=args.overwrite)
    print("Figures written from saved artifacts only (no training or evaluation):")
    for path in written:
        print(path)
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        print("[ERROR] Interrupted; completed artifacts were kept", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        if args.verbose:
            traceback.print_exc()
        print(f"[ERROR] {type(error).__name__}: {error}", file=sys.stderr)
        return 2
