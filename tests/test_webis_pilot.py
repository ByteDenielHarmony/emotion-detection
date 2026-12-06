"""Verify blind Webis sampling end to end using only synthetic raw files."""

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from random import Random
from zipfile import ZipFile

import pytest

from emotion_detection.datasets import download, webis_draw, webis_pilot
from emotion_detection.datasets.sources import (
    DEFAULT_RELEASE,
    ENGLISH_LABELS,
    get_reference_sources,
)


def _raw_inputs(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, enough: bool = True
) -> None:
    sources = []
    overlap_texts = []
    reference = root / 'data/raw/reference_baselines' / DEFAULT_RELEASE
    for source in get_reference_sources(track='a', language='eng'):
        path = reference / source.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        text = f'Synthetic reference Track A example for {source.split}'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id', 'text', *ENGLISH_LABELS])
            writer.writerow([source.split, text, 0, 0, 0, 0, 0])
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        sources.append(replace(source, sha256=checksum))
        overlap_texts.append(text.upper().replace(' ', '  '))
    monkeypatch.setattr(webis_pilot, 'get_reference_sources', lambda **kwargs: sources)

    communities = [sub for subs in webis_pilot.SUBREDDITS.values() for sub in subs[:2]]
    communities.extend(f'community{number}' for number in range(12))
    records = [
        {
            'id': f'{subreddit}-{index}',
            'subreddit': subreddit.upper(),
            'summary': f'This is synthetic summary number {index} from {subreddit}.',
            'content': 'This field should not be used.',
            'author': 'Do not include this field.',
        }
        for subreddit in communities
        for index in range(8 if enough else 1)
    ]
    records.extend(
        {'id': f'overlap-{index}', 'subreddit': 'community0', 'summary': text}
        for index, text in enumerate(overlap_texts)
    )
    duplicate = records[0]['summary'].upper().replace(' ', '  ')
    records.append({'id': 'duplicate', 'subreddit': 'community1', 'summary': duplicate})
    records.append({'id': 'too-short', 'subreddit': 'community2', 'summary': '[deleted]'})

    archive, webis = download.webis_archive(root)
    archive.parent.mkdir(parents=True)
    with ZipFile(archive, 'w') as stream:
        lines = '\n'.join(json.dumps(record) for record in records) + '\n'
        stream.writestr(f'webis/{webis_pilot.ARCHIVE_MEMBER}', lines)
    webis = replace(webis, sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(download, '_WEBIS_SOURCE', webis)


def test_pilot_is_reproducible_and_keeps_sampling_hints_out_of_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _raw_inputs(tmp_path, monkeypatch)
    pilot = tmp_path / 'pilot'
    repeat = tmp_path / 'repeat'
    assert webis_pilot.main([str(pilot), '--project-root', str(tmp_path)]) == 0
    webis_pilot.build_pilot(tmp_path, repeat, seed=42)
    for name in ('pilot-100.csv', 'selection.json'):
        assert (pilot / name).read_bytes() == (repeat / name).read_bytes()

    with (pilot / 'pilot-100.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['id', 'text']
        rows = list(reader)
    record = json.loads((pilot / 'selection.json').read_text(encoding='utf-8'))
    selected = record['selected']
    assert [row['id'] for row in rows] == [item['id'] for item in selected]
    assert len({row['id'] for row in rows}) == len({row['text'] for row in rows}) == 100
    assert Counter(item['emotion_hint'] for item in selected) == {
        None: 50,
        **dict.fromkeys(ENGLISH_LABELS, 10),
    }
    assert max(Counter(item['subreddit'] for item in selected).values()) == 5
    for item in selected:
        hint = item['emotion_hint']
        if hint is not None:
            assert item['subreddit'] in webis_pilot.SUBREDDITS[hint]
        assert 'text' not in item and 'author' not in item
        assert not item['source_id'].startswith('overlap-')
    assert record['counts']['track_a_overlaps'] == 3
    assert record['counts']['duplicates_removed'] == 1
    assert record['counts']['excluded_length_or_placeholder'] == 1
    assert 'synthetic summary' not in capsys.readouterr().out
    with pytest.raises(FileExistsError, match='already exists'):
        webis_pilot.build_pilot(tmp_path, pilot, seed=7)


def test_quota_shortage_does_not_publish_a_partial_pilot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _raw_inputs(tmp_path, monkeypatch, enough=False)
    output = tmp_path / 'pilot'
    with pytest.raises(ValueError, match=r'Only 2/10 eligible summaries .* anger'):
        webis_pilot.build_pilot(tmp_path, output, seed=42)
    assert not output.exists()
    assert not list(tmp_path.glob('.webis-pilot-*'))


def _round_config(
    path: Path, label: str, *, seed: int, targeted: int, broad: int, cap: int
) -> None:
    subreddits = json.dumps(webis_pilot.SUBREDDITS[label][:2])
    path.write_text(
        f'seed = {seed}\nbroad_count = {broad}\nmax_per_subreddit = {cap}\n'
        f'[groups.{label}]\ncount = {targeted}\nsubreddits = {subreddits}\n',
        encoding='utf-8',
    )


def _csv_ids(path: Path) -> set[str]:
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['id', 'text']
        return {row['id'] for row in reader}


def test_round_configs_share_the_pilot_and_draw_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _raw_inputs(tmp_path, monkeypatch)
    pilot = tmp_path / 'pilot'
    webis_pilot.build_pilot(tmp_path, pilot, seed=42)
    frozen_pilot = tmp_path / webis_draw.PILOT_PATH
    frozen_pilot.parent.mkdir(parents=True)
    (pilot / 'pilot-100.csv').rename(frozen_pilot)
    pilot_ids = _csv_ids(frozen_pilot)

    config = tmp_path / 'round-1.toml'
    first = tmp_path / 'round-1'
    _round_config(config, 'anger', seed=3, targeted=2, broad=3, cap=2)
    args = [str(first), '--config', str(config), '--project-root', str(tmp_path)]
    assert webis_draw.main(args) == 0
    first_ids = _csv_ids(first / 'webis-round-1.csv')
    assert len(first_ids) == 5

    config = tmp_path / 'round-2.toml'
    second = tmp_path / 'round-2'
    _round_config(config, 'joy', seed=7, targeted=3, broad=4, cap=2)
    batch_csv = webis_draw.draw_batch(tmp_path, config, second)
    assert batch_csv == second / 'webis-round-2.csv'
    second_ids = _csv_ids(batch_csv)
    all_ids = pilot_ids | first_ids | second_ids
    assert len(second_ids) == 7
    assert len(all_ids) == 112
    record = json.loads((second / 'selection.json').read_text(encoding='utf-8'))
    assert record['seed'] == 7
    assert Counter(item['emotion_hint'] for item in record['selected']) == {
        'joy': 3,
        None: 4,
    }

    config = tmp_path / 'unfillable.toml'
    _round_config(config, 'anger', seed=11, targeted=6, broad=0, cap=3)
    unfillable = tmp_path / 'unfillable'
    with pytest.raises(ValueError, match='eligible summaries for the anger draw'):
        webis_draw.draw_batch(tmp_path, config, unfillable)
    assert not unfillable.exists()

    with closing(sqlite3.connect(tmp_path / webis_draw.HISTORY_PATH)) as log:
        assert {item for (item,) in log.execute('SELECT id FROM drawn_ids')} == all_ids


def test_history_excludes_a_summary_even_if_it_logged_a_later_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _raw_inputs(tmp_path, monkeypatch)
    archive, _ = download.webis_archive(tmp_path)
    # The fixture has 22 communities of eight rows, three overlaps, then the duplicate.
    duplicate_row = 180
    with closing(sqlite3.connect(':memory:')) as pool, pool:
        counts = webis_pilot.index_archive(
            pool, archive, set(), Random(42), drawn_rows=frozenset({duplicate_row})
        )
        kept = {row for (row,) in pool.execute('SELECT archive_row FROM candidates')}
    assert counts['previously_drawn_removed'] == 1
    assert 1 not in kept and duplicate_row not in kept


def test_round_excludes_subreddits_from_targeted_and_broad_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _raw_inputs(tmp_path, monkeypatch)
    pilot = tmp_path / webis_draw.PILOT_PATH
    pilot.parent.mkdir(parents=True)
    pilot.write_text(
        'id,text\nwebis-tldr-17-9,This is synthetic summary number 0 from vent.\n',
        encoding='utf-8',
    )
    config = tmp_path / 'round.toml'
    config.write_text(
        'seed = 42\nbroad_count = 156\nmax_per_subreddit = 8\n'
        'exclude_subreddits = ["Rant", "community0"]\n'
        '[groups.anger]\ncount = 3\nsubreddits = ["rant", "vent"]\n',
        encoding='utf-8',
    )

    output = tmp_path / 'round'
    batch_csv = webis_draw.draw_batch(tmp_path, config, output)
    assert len(_csv_ids(batch_csv)) == 159
    record = json.loads((output / 'selection.json').read_text(encoding='utf-8'))
    assert record['excluded_subreddits'] == ['rant', 'community0']
    assert record['counts']['excluded_subreddit_rows'] == 16
    assert record['groups_in_draw_order'][0]['subreddits'] == ['vent']
    assert {item['subreddit'] for item in record['selected']}.isdisjoint(
        {'rant', 'community0'}
    )
