"""Draw a configured Webis enrichment batch and record its IDs across rounds."""

import argparse
import csv
import re
import sqlite3
import tomllib
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from emotion_detection.datasets.acquisition import AcquisitionError
from emotion_detection.datasets.reference import PROJECT_ROOT
from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS
from emotion_detection.datasets.webis_pilot import (
    ARCHIVE_MEMBER,
    MAX_WORDS,
    MIN_WORDS,
    WEBIS_ID_PREFIX,
    DrawGroup,
    index_archive,
    select_summaries,
    verified_webis_inputs,
    write_selection,
)

PILOT_PATH = Path('data/annotation/track-a/webis-pilot-v1.csv')
HISTORY_PATH = Path('data/processed/webis-tldr-17/drawn-ids.sqlite3')


@dataclass(frozen=True)
class DrawPlan:
    seed: int
    max_per_subreddit: int
    groups: tuple[DrawGroup, ...]
    excluded_subreddits: tuple[str, ...]


def _integer(value: object, field: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f'{field} must be an integer of at least {minimum}')
    return value


def _subreddit_names(names: object, field: str) -> tuple[str, ...]:
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise TypeError(f'{field} must be a list of subreddit names')
    subreddits = tuple(name.strip().lower() for name in names)
    if len(set(subreddits)) != len(subreddits) or any(
        re.fullmatch(r'[a-z0-9_]+', name) is None for name in subreddits
    ):
        raise ValueError(f'{field} must contain distinct bare subreddit names')
    return subreddits


def _subreddit_group(emotion: str, table: object, excluded: set[str]) -> DrawGroup:
    if emotion not in ENGLISH_LABELS:
        raise ValueError(f'Unknown emotion group: {emotion}')
    if not isinstance(table, dict) or set(table) != {'count', 'subreddits'}:
        raise ValueError(f'groups.{emotion} must specify count and subreddits')
    names = _subreddit_names(table['subreddits'], f'groups.{emotion}.subreddits')
    subreddits = tuple(name for name in names if name not in excluded)
    count = _integer(table['count'], f'groups.{emotion}.count')
    if count and not subreddits:
        raise ValueError(f'No eligible subreddits for groups.{emotion}')
    return DrawGroup(emotion, subreddits, count)


def load_draw_plan(config: Path) -> DrawPlan:
    """Read the round quotas and subreddit pools from a TOML file."""
    with config.open('rb') as stream:
        data = tomllib.load(stream)
    fields = {'seed', 'max_per_subreddit', 'broad_count', 'groups', 'exclude_subreddits'}
    unknown = set(data) - fields
    if unknown:
        raise ValueError(f'Unknown draw config fields: {", ".join(sorted(unknown))}')
    seed = _integer(data.get('seed'), 'seed')
    cap = _integer(data.get('max_per_subreddit'), 'max_per_subreddit', minimum=1)
    broad = _integer(data.get('broad_count'), 'broad_count')
    excluded = _subreddit_names(data.get('exclude_subreddits', []), 'exclude_subreddits')
    excluded_set = set(excluded)
    tables = data.get('groups', {})
    if not isinstance(tables, dict):
        raise TypeError('groups must be a table keyed by emotion')
    targeted = [
        _subreddit_group(emotion, table, excluded_set)
        for emotion, table in tables.items()
    ]
    for group in targeted:
        if group.count > cap * len(group.subreddits):
            raise ValueError(
                f'{group.emotion_hint} quota exceeds its subreddit cap and pool size'
            )
    groups = tuple(
        group for group in (*targeted, DrawGroup(None, (), broad)) if group.count
    )
    if not groups:
        raise ValueError('The draw needs at least one positive quota')
    return DrawPlan(seed, cap, groups, excluded)


def _pilot_ids(path: Path) -> set[str]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or 'id' not in reader.fieldnames:
            raise ValueError('The frozen Webis pilot needs an id column')
        ids = [row['id'] for row in reader]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('The frozen Webis pilot needs nonempty, unique IDs')
    return set(ids)


def _archive_row(sample_id: str) -> int:
    match = re.fullmatch(rf'{WEBIS_ID_PREFIX}([1-9][0-9]*)', sample_id or '')
    if match is None:
        raise ValueError('Expected a stable Webis archive row ID in the pilot or log')
    return int(match[1])


def _check_destination(output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output directory already exists: {output}')


def draw_batch(project_root: Path, config: Path, output: Path) -> Path:
    """Reserve a complete draw's IDs in the shared log and return its CSV path."""
    _check_destination(output)
    filename = f'webis-{output.name}.csv'
    plan = load_draw_plan(config)
    pilot_ids = _pilot_ids(project_root / PILOT_PATH)
    archive, source, track_a_keys, track_a_hashes = verified_webis_inputs(project_root)
    history_path = project_root / HISTORY_PATH
    history_path.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = Random(plan.seed)

    with closing(sqlite3.connect(history_path, timeout=0)) as log, log:
        log.execute('BEGIN IMMEDIATE')
        log.execute('CREATE TABLE IF NOT EXISTS drawn_ids (id TEXT PRIMARY KEY NOT NULL)')
        logged_ids = {item for (item,) in log.execute('SELECT id FROM drawn_ids')}
        excluded_rows = frozenset(_archive_row(item) for item in logged_ids | pilot_ids)
        with TemporaryDirectory(prefix='.webis-draw-', dir=output.parent) as temp:
            scratch = Path(temp)
            with closing(sqlite3.connect(scratch / 'pool.sqlite3')) as pool, pool:
                counts = index_archive(
                    pool,
                    archive,
                    track_a_keys,
                    rng,
                    drawn_rows=excluded_rows,
                    excluded_subreddits=plan.excluded_subreddits,
                )
                chosen = select_summaries(
                    pool, rng, plan.groups, max_per_subreddit=plan.max_per_subreddit
                )
            provenance = {
                'webis': {
                    'doi': source.repository,
                    'revision': source.revision,
                    'sha256': source.sha256,
                },
                'archive_member': ARCHIVE_MEMBER,
                'track_a_release': DEFAULT_RELEASE,
                'track_a_source_sha256': track_a_hashes,
                'seed': plan.seed,
                'max_per_subreddit': plan.max_per_subreddit,
                'excluded_subreddits': plan.excluded_subreddits,
                'summary_word_range': [MIN_WORDS, MAX_WORDS],
                'groups_in_draw_order': [
                    {
                        'emotion_hint': group.emotion_hint,
                        'subreddits': group.subreddits,
                        'count': group.count,
                    }
                    for group in plan.groups
                ],
                'previously_drawn_id_count': len(excluded_rows),
                'counts': counts,
            }
            staged = scratch / 'batch'
            write_selection(staged, filename, chosen, provenance)
            new_ids = (pilot_ids | {item.id for item in chosen}) - logged_ids
            log.executemany(
                'INSERT INTO drawn_ids VALUES (?)', ((item,) for item in sorted(new_ids))
            )
            _check_destination(output)
            # Record draws before making the batch visible, even if publishing fails.
            log.commit()
            staged.rename(output)
    return output / filename


def main(argv: list[str] | None = None) -> int:
    """Run one drawing round against the pinned local sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New output directory.')
    parser.add_argument('--config', required=True, type=Path, help='Round TOML file.')
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    try:
        batch_csv = draw_batch(root, args.config, args.output.absolute())
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            parser.exit(2, f'[ERROR] Another draw is using {root / HISTORY_PATH}\n')
        parser.exit(2, f'[ERROR] {error}\n')
    except (
        AcquisitionError,
        BadZipFile,
        OSError,
        TypeError,
        ValueError,
        sqlite3.Error,
        csv.Error,
    ) as error:
        parser.exit(2, f'[ERROR] {error}\n')
    print(f'Wrote batch to {batch_csv}')
    print(f'Draw history: {root / HISTORY_PATH}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
