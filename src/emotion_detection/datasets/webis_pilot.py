"""Sample a 100-summary Webis-TLDR-17 pilot without emotion labels or text cues."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from random import Random
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from emotion_detection.datasets.acquisition import (
    AcquisitionError,
    read_source,
    verify_source,
)
from emotion_detection.datasets.download import webis_archive
from emotion_detection.datasets.reference import PROJECT_ROOT
from emotion_detection.datasets.sources import (
    DEFAULT_RELEASE,
    ENGLISH_LABELS,
    get_reference_sources,
)

ARCHIVE_MEMBER = 'corpus-webis-tldr-17.json'
BROAD_COUNT = 50
PER_EMOTION_COUNT = 10
SUBREDDIT_CAP = 5
MIN_WORDS, MAX_WORDS = 5, 60
PLACEHOLDERS = {'[deleted]', '[removed]', 'deleted', 'removed'}

# These are community-topic hypotheses, set without reading corpus summaries.
SUBREDDITS = {
    'anger': ('rant', 'vent', 'talesfromretail', 'talesfromtechsupport', 'pettyrevenge'),
    'fear': (
        'nosleep',
        'letsnotmeet',
        'paranormal',
        'thetruthishere',
        'shortscarystories',
    ),
    'joy': (
        'happy',
        'casualconversation',
        'mademesmile',
        'fitness',
        'loseit',
        'getmotivated',
    ),
    'sadness': ('offmychest', 'depression', 'griefsupport', 'breakups', 'relationships'),
    'surprise': (
        'tifu',
        'glitch_in_the_matrix',
        'todayilearned',
        'mildlyinteresting',
        'unexpected',
    ),
}


@dataclass(frozen=True)
class SelectedSummary:
    archive_row: int
    source_id: str
    subreddit: str
    text: str
    emotion_hint: str | None

    @property
    def id(self) -> str:
        # Source IDs are bare Reddit IDs; archive row also distinguishes namespaces.
        return f'webis-tldr-17-{self.archive_row}'


def _text_key(text: str) -> str:
    return ' '.join(text.lower().split())


def _track_a_overlap_keys(project_root: Path) -> tuple[set[str], dict[str, str]]:
    root = project_root / 'data/raw/reference_baselines' / DEFAULT_RELEASE
    keys, hashes = set(), {}
    for source in get_reference_sources(track='a', language='eng'):
        path = root / source.relative_path
        if not path.is_file():
            raise ValueError(
                'Missing raw English Track A files; run emotion data download --dataset semeval'
            )
        verify_source(path, source)
        keys.update(_text_key(text) for text in read_source(path, source)['text'])
        hashes[source.split] = source.sha256
    return keys, hashes


def _archive_rows(archive: Path) -> Iterator[tuple[int, dict]]:
    with ZipFile(archive) as source:
        members = [
            member
            for member in source.namelist()
            if PurePosixPath(member).name == ARCHIVE_MEMBER and not member.endswith('/')
        ]
        if len(members) != 1:
            raise ValueError(f'Expected exactly one {ARCHIVE_MEMBER} in the Webis ZIP')
        with TextIOWrapper(source.open(members[0]), encoding='utf-8-sig') as stream:
            for number, line in enumerate(stream, start=1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    raise ValueError(f'Invalid JSON in Webis row {number}') from None
                if not isinstance(row, dict):
                    raise TypeError(f'Expected a JSON object in Webis row {number}')
                yield number, row


def _eligible_rows(
    archive: Path, excluded: set[str], rng: Random, counts: Counter[str]
) -> Iterator[tuple[int, str, str, str, bytes, int]]:
    for number, row in _archive_rows(archive):
        counts['archive_rows'] += 1
        source_id = row.get('id')
        subreddit = row.get('subreddit')
        text = row.get('summary')
        if (
            not isinstance(source_id, str)
            or not source_id.strip()
            or not isinstance(subreddit, str)
            or not subreddit.strip()
            or not isinstance(text, str)
        ):
            counts['missing_required_fields'] += 1
            continue
        key = _text_key(text)
        words = key.split()
        if (
            not MIN_WORDS <= len(words) <= MAX_WORDS
            or key in PLACEHOLDERS
            or all(word.startswith(('http://', 'https://', 'www.')) for word in words)
        ):
            counts['excluded_length_or_placeholder'] += 1
            continue
        if key in excluded:
            counts['track_a_overlaps'] += 1
            continue
        counts['eligible_before_deduplication'] += 1
        community = subreddit.strip().lower()
        digest = hashlib.sha256(key.encode('utf-8')).digest()
        yield number, source_id, community, text, digest, rng.getrandbits(63)


def _index_archive(
    pool: sqlite3.Connection, archive: Path, excluded: set[str], rng: Random
) -> Counter[str]:
    # Keep only candidate fields on disk; the original JSONL is never extracted.
    pool.execute("""
        CREATE TABLE candidates (
            archive_row INTEGER PRIMARY KEY,
            source_id TEXT NOT NULL,
            subreddit TEXT NOT NULL,
            text TEXT NOT NULL,
            text_key BLOB NOT NULL UNIQUE,
            rank INTEGER NOT NULL
        )
    """)
    counts: Counter[str] = Counter()
    pool.executemany(
        'INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(text_key) DO NOTHING',
        _eligible_rows(archive, excluded, rng, counts),
    )
    unique_count = pool.total_changes
    counts['unique_eligible'] = unique_count
    counts['duplicates_removed'] = counts['eligible_before_deduplication'] - unique_count
    pool.execute('CREATE INDEX by_rank ON candidates (rank, archive_row)')
    pool.execute('CREATE INDEX by_subreddit ON candidates (subreddit, rank, archive_row)')
    return counts


def _draw(
    pool: sqlite3.Connection,
    count: int,
    emotion_hint: str | None,
    picked_rows: set[int],
    subreddit_counts: Counter[str],
) -> list[SelectedSummary]:
    subreddits = SUBREDDITS[emotion_hint] if emotion_hint is not None else ()
    query = 'SELECT archive_row, source_id, subreddit, text FROM candidates'
    if subreddits:
        placeholders = ', '.join('?' for _ in subreddits)
        query += f' WHERE subreddit IN ({placeholders})'
    picked = []
    with closing(pool.execute(query + ' ORDER BY rank, archive_row', subreddits)) as rows:
        for number, source_id, subreddit, text in rows:
            if number in picked_rows or subreddit_counts[subreddit] >= SUBREDDIT_CAP:
                continue
            summary = SelectedSummary(number, source_id, subreddit, text, emotion_hint)
            picked.append(summary)
            picked_rows.add(number)
            subreddit_counts[subreddit] += 1
            if len(picked) == count:
                return picked
    group = emotion_hint if emotion_hint is not None else 'broad'
    raise ValueError(
        f'Only {len(picked)}/{count} eligible summaries for the {group} draw'
    )


def _select(pool: sqlite3.Connection, rng: Random) -> list[SelectedSummary]:
    picked_rows: set[int] = set()
    subreddit_counts: Counter[str] = Counter()
    selected = []
    for emotion in ENGLISH_LABELS:
        selected.extend(
            _draw(pool, PER_EMOTION_COUNT, emotion, picked_rows, subreddit_counts)
        )
    selected.extend(_draw(pool, BROAD_COUNT, None, picked_rows, subreddit_counts))
    rng.shuffle(selected)
    return selected


def _write_pilot(
    directory: Path, selected: list[SelectedSummary], provenance: dict
) -> None:
    directory.mkdir()
    with (directory / 'pilot-100.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['id', 'text'])
        writer.writerows((row.id, row.text) for row in selected)
    provenance['selected'] = [
        {
            'id': row.id,
            'archive_row': row.archive_row,
            'source_id': row.source_id,
            'subreddit': row.subreddit,
            'sampling_group': 'broad' if row.emotion_hint is None else 'subreddit',
            'emotion_hint': row.emotion_hint,
        }
        for row in selected
    ]
    (directory / 'selection.json').write_text(
        json.dumps(provenance, indent=2) + '\n', encoding='utf-8'
    )


def build_pilot(project_root: Path, output: Path, *, seed: int) -> None:
    """Create both pilot files from pinned local sources, with no text in logs."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output directory already exists: {output}')
    archive, source = webis_archive(project_root)
    if not archive.is_file():
        raise ValueError('Missing Webis ZIP; run emotion data download --dataset webis')
    excluded, track_a_hashes = _track_a_overlap_keys(project_root)
    verify_source(archive, source)
    rng = Random(seed)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.webis-pilot-', dir=output.parent) as temp:
        scratch = Path(temp)
        with closing(sqlite3.connect(scratch / 'pool.sqlite3')) as pool, pool:
            counts = _index_archive(pool, archive, excluded, rng)
            selected = _select(pool, rng)
        provenance = {
            'webis': {
                'doi': source.repository,
                'revision': source.revision,
                'sha256': source.sha256,
            },
            'archive_member': ARCHIVE_MEMBER,
            'track_a_release': DEFAULT_RELEASE,
            'track_a_source_sha256': track_a_hashes,
            'seed': seed,
            'broad_count': BROAD_COUNT,
            'subreddit_count_per_emotion': PER_EMOTION_COUNT,
            'max_per_subreddit': SUBREDDIT_CAP,
            'summary_word_range': [MIN_WORDS, MAX_WORDS],
            'subreddit_pools': SUBREDDITS,
            'deduplication': 'Keep the first row per lowercased, whitespace-normalized summary.',
            'draw_order': 'Rank by seeded random priority; draw subreddit groups, then broad.',
            'counts': counts,
        }
        staged = scratch / 'pilot'
        _write_pilot(staged, selected, provenance)
        staged.rename(output)


def main(argv: list[str] | None = None) -> int:
    """Run the sampler against the downloaded Webis and English Track A files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New output directory.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42).')
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    args = parser.parse_args(argv)
    try:
        build_pilot(args.project_root.resolve(), args.output, seed=args.seed)
    except (
        AcquisitionError,
        BadZipFile,
        OSError,
        TypeError,
        ValueError,
        sqlite3.Error,
    ) as error:
        parser.exit(2, f'[ERROR] {error}\n')
    print(f'Wrote 100 summaries to {args.output / "pilot-100.csv"} (seed {args.seed}).')
    print(f'Coordinator-only sampling record: {args.output / "selection.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
