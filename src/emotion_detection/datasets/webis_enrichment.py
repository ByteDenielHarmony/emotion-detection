"""Build and load resolved Webis training additions for English Track A."""

import argparse
import csv
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow

from emotion_detection.datasets.reference import (
    PROJECT_ROOT,
    load_prepared_reference_dataset,
)
from emotion_detection.datasets.reference_types import (
    ReferenceDataset,
    prepared_fingerprint,
)
from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS
from emotion_detection.datasets.webis_pilot import webis_text_key

ADDITION_COLUMNS = ('id', 'text', *ENGLISH_LABELS)


def _read_csv(
    path: Path, required: tuple[str, ...]
) -> tuple[dict[str, dict[str, str]], str]:
    """Read unique, well-formed ID records and hash the exact input bytes."""
    content = path.read_bytes()
    stream = io.StringIO(content.decode('utf-8-sig'), newline='')
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not set(required).issubset(fields):
        raise ValueError(
            f'{path}: expected unique columns including {", ".join(required)}'
        )
    rows = {}
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f'{path}:{reader.line_num}: wrong number of fields')
        identifier = row['id']
        if not identifier or identifier != identifier.strip() or identifier in rows:
            raise ValueError(f'{path}:{reader.line_num}: invalid or duplicate ID')
        rows[identifier] = row
    if not rows:
        raise ValueError(f'{path}: no records')
    return rows, hashlib.sha256(content).hexdigest()


def _read_round(directory: Path) -> tuple[pd.DataFrame, dict]:
    batch = directory / f'webis-{directory.name}.csv'
    resolved = directory / 'resolved.csv'
    texts, batch_sha256 = _read_csv(batch, ('id', 'text'))
    labels, resolved_sha256 = _read_csv(resolved, ('id', *ENGLISH_LABELS, 'needs_review'))
    if texts.keys() != labels.keys():
        missing, extra = texts.keys() - labels.keys(), labels.keys() - texts.keys()
        raise ValueError(
            f'{resolved}: IDs do not cover the batch '
            f'({len(missing)} missing, {len(extra)} extra)'
        )
    rows = []
    flagged = 0
    for identifier, original in texts.items():
        decision = labels[identifier]
        for field in (*ENGLISH_LABELS, 'needs_review'):
            if decision[field] not in {'0', '1'}:
                raise ValueError(f'{resolved}: {field} for {identifier!r} must be 0 or 1')
        flagged += int(decision['needs_review'])
        rows.append(
            {
                'id': identifier,
                'text': original['text'],
                **{name: int(decision[name]) for name in ENGLISH_LABELS},
            }
        )
    return pd.DataFrame(rows, columns=ADDITION_COLUMNS), {
        'round': directory.name,
        'batch': batch.name,
        'batch_sha256': batch_sha256,
        'resolved_sha256': resolved_sha256,
        'rows': len(rows),
        'needs_review_rows_included': flagged,
    }


def _base_identity(base: ReferenceDataset) -> dict:
    return {
        'track': base.metadata['track'],
        'language': base.metadata['language'],
        'release': base.metadata['release'],
        'label_names': list(base.label_names),
        'prepared_fingerprints': base.metadata['prepared_fingerprints'],
    }


def _validate_additions(additions: pd.DataFrame, base: ReferenceDataset) -> None:
    """Reject malformed candidates and overlaps without changing the base splits."""
    if additions.empty or tuple(additions.columns) != ADDITION_COLUMNS:
        raise ValueError(
            'Webis additions must contain id, text, and the five English labels'
        )
    if not additions[list(ENGLISH_LABELS)].isin((0, 1)).all().all():
        raise ValueError('Webis additions require five binary labels on every row')
    used_ids, used_texts = set(), set()
    for frame in (base.train, base.dev, base.test):
        used_ids.update(frame['id'])
        used_texts.update(frame['text'].map(webis_text_key))
    for identifier, text in additions[['id', 'text']].itertuples(index=False, name=None):
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier != identifier.strip()
        ):
            raise ValueError('Webis additions contain an invalid ID')
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f'Webis addition {identifier!r} has blank or invalid text')
        key = webis_text_key(text)
        if identifier in used_ids or key in used_texts:
            raise ValueError(
                f'Webis addition {identifier!r} overlaps SemEval or another addition'
            )
        used_ids.add(identifier)
        used_texts.add(key)


def prepare_webis_enrichment(
    output: Path,
    rounds: list[Path],
    *,
    project_root: Path,
    release: str = DEFAULT_RELEASE,
) -> int:
    """Publish validated training additions and their provenance in a new directory."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output directory already exists: {output}')
    if not rounds or len({directory.name for directory in rounds}) != len(rounds):
        raise ValueError('Specify at least one uniquely named Webis round')
    base = load_prepared_reference_dataset(
        'a', 'eng', release=release, project_root=project_root
    )
    frames, provenance = [], []
    for directory in rounds:
        rows, record = _read_round(directory)
        frames.append(rows)
        provenance.append(record)
    additions = pd.concat(frames, ignore_index=True)
    _validate_additions(additions, base)
    metadata = {
        'schema_version': 1,
        'dataset': 'webis-tldr-17',
        'base': _base_identity(base),
        'rounds': provenance,
        'rows': len(additions),
        'fingerprint': prepared_fingerprint(additions),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.webis-enrichment-', dir=output.parent) as temp:
        staged = Path(temp) / 'additions'
        staged.mkdir()
        additions.to_parquet(staged / 'additions.parquet', index=False)
        (staged / 'metadata.json').write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8'
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f'Output directory already exists: {output}')
        staged.rename(output)
    return len(additions)


def append_webis_enrichment(base: ReferenceDataset, artifact: Path) -> ReferenceDataset:
    """Read the additions, verify compatibility, and append them to training only."""
    try:
        metadata = json.loads((artifact / 'metadata.json').read_text(encoding='utf-8'))
        if (
            not isinstance(metadata, dict)
            or metadata.get('schema_version') != 1
            or metadata.get('dataset') != 'webis-tldr-17'
            or not isinstance(metadata.get('rounds'), list)
            or not metadata['rounds']
        ):
            raise ValueError('Invalid Webis enrichment metadata')
        if metadata.get('base') != _base_identity(base):
            raise ValueError(
                'Webis enrichment was built against a different prepared dataset'
            )
        additions = pd.read_parquet(artifact / 'additions.parquet')
        if len(additions) != metadata.get('rows') or prepared_fingerprint(
            additions
        ) != metadata.get('fingerprint'):
            raise ValueError('Webis additions row count or fingerprint mismatch')
        _validate_additions(additions, base)
    except (OSError, ValueError, pyarrow.ArrowException) as error:
        raise ValueError(f'{artifact}: {error}') from error

    train = pd.concat(
        [
            base.train,
            additions.assign(
                source_row=additions.index, source_language='eng', source_split='train'
            ),
        ],
        ignore_index=True,
    )
    counts = base.metadata['split_counts']
    return replace(
        base,
        train=train,
        metadata={
            **base.metadata,
            'preparation_variant': f'{base.metadata["preparation_variant"]}+webis-v1',
            'enrichment': metadata,
            'policies': {
                **base.metadata['policies'],
                'annotations': 'Original SemEval Track A labels and resolved Webis labels',
                'webis_overlap': 'Reject duplicate IDs and lowercased, whitespace-normalized text',
            },
            'split_counts': {
                **counts,
                'train': {
                    **counts['train'],
                    'input_rows': counts['train']['input_rows'] + len(additions),
                    'output_rows': len(train),
                },
            },
            'prepared_fingerprints': {
                **base.metadata['prepared_fingerprints'],
                'train': prepared_fingerprint(train),
            },
        },
    )


def main(argv: list[str] | None = None) -> int:
    """Build the artifact from explicitly selected, completely resolved rounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New output directory.')
    parser.add_argument(
        '--round',
        dest='rounds',
        action='append',
        type=Path,
        required=True,
        help='Directory with webis-<directory-name>.csv and resolved.csv; repeat in order.',
    )
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--release', default=DEFAULT_RELEASE)
    args = parser.parse_args(argv)
    try:
        count = prepare_webis_enrichment(
            args.output, args.rounds, project_root=args.project_root, release=args.release
        )
    except (OSError, ValueError, csv.Error, pyarrow.ArrowException) as error:
        parser.exit(2, f'[ERROR] {error}\n')
    print(f'Wrote {count} Webis training additions to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
