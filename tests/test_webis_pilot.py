"""Verify blind Webis sampling end to end using only synthetic raw files."""

import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from emotion_detection.datasets import download, webis_pilot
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
