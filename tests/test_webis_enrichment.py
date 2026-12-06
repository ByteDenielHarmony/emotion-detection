"""Verify that adjudicated Webis data extends only English Track A training."""

import json
from dataclasses import replace

import pandas as pd
import pytest

from emotion_detection.cli import main
from emotion_detection.datasets import webis_enrichment as webis
from emotion_detection.datasets.reference_labeled import prepare_labeled_track
from emotion_detection.datasets.reference_types import prepared_fingerprint
from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS


@pytest.fixture
def base(tmp_path, monkeypatch):
    frames = {
        split: pd.DataFrame(
            [{'id': split, 'text': f'{split} text', **dict.fromkeys(ENGLISH_LABELS, 0)}]
        )
        for split in ('train', 'dev', 'test')
    }
    dataset, _ = prepare_labeled_track(
        frames, track='a', label_names=ENGLISH_LABELS, language='eng', source_metadata=[]
    )
    dataset.metadata['release'] = DEFAULT_RELEASE

    def load(track, language, *, release, project_root):
        assert (track, language, release, project_root) == (
            'a',
            'eng',
            DEFAULT_RELEASE,
            tmp_path,
        )
        return dataset

    monkeypatch.setattr(webis, 'load_prepared_reference_dataset', load)
    monkeypatch.setattr('emotion_detection.datasets.load_prepared_reference_dataset', load)
    return dataset


@pytest.fixture
def rounds(tmp_path):
    first, second = tmp_path / 'round-01', tmp_path / 'round-02'
    for folder in (first, second):
        folder.mkdir()
    (first / 'webis-round-01.csv').write_text(
        'id,text,translated_text\n'
        'webis-1,"Original,\nfirst summary",Translation\n'
        'webis-2,Another original,Translation\n',
        encoding='utf-8',
    )
    (second / 'webis-round-02.csv').write_text(
        'id,text\nwebis-3,Third summary\n', encoding='utf-8'
    )
    header = 'id,anger,fear,joy,sadness,surprise,needs_review,source\n'
    (first / 'resolved.csv').write_text(
        header + 'webis-2,0,0,0,0,0,0,consensus\nwebis-1,1,0,1,0,0,1,ai\n',
        encoding='utf-8',
    )
    (second / 'resolved.csv').write_text(
        header + 'webis-3,0,1,0,0,0,0,annotator_a\n', encoding='utf-8'
    )
    return [first, second]


def test_training_cli_appends_all_resolved_rows_only_with_flag(
    tmp_path, base, rounds, monkeypatch
):
    from emotion_detection.experiments import reference

    artifact = tmp_path / 'enrichment'
    assert (
        webis.main(
            [
                str(artifact),
                '--project-root',
                str(tmp_path),
                '--round',
                str(rounds[0]),
                '--round',
                str(rounds[1]),
            ]
        )
        == 0
    )
    calls = []

    class Model:
        def __init__(self, **options):
            pass

        def fit(self, train, dev, *, data_metadata, **options):
            pd.testing.assert_frame_equal(train.iloc[: len(base.train)], base.train)
            assert dev is base.dev
            calls.append((train, data_metadata))
            self.run_dir = tmp_path / 'run'

    def evaluate(model, test, **options):
        assert test is base.test

    monkeypatch.setattr(reference, 'TrackAClassifier', Model)
    monkeypatch.setattr(reference, 'evaluate_reference_test', evaluate)
    command = [
        'train',
        'reference',
        '--track',
        'a',
        '--device',
        'cpu',
        '--project-root',
        str(tmp_path),
    ]
    assert main(command) == 0
    assert main([*command, '--enriched-data', str(artifact)]) == 0
    normal, normal_metadata = calls[0]
    train, metadata = calls[1]
    assert normal is base.train and 'enrichment' not in normal_metadata
    assert train['id'].tolist() == ['train', 'webis-1', 'webis-2', 'webis-3']
    assert train['text'].tolist()[1:] == [
        'Original,\nfirst summary',
        'Another original',
        'Third summary',
    ]
    assert train.loc[1:, list(ENGLISH_LABELS)].values.tolist() == [
        [1, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
    ]
    assert metadata['enrichment']['rounds'][0]['needs_review_rows_included'] == 1
    assert metadata['enrichment']['rows'] == 3
    assert metadata['prepared_fingerprints'] == {
        **base.metadata['prepared_fingerprints'],
        'train': prepared_fingerprint(train),
    }

    assert main(
        [
            'train',
            'english',
            '--model',
            'bilstm',
            '--track',
            'a',
            '--device',
            'cpu',
            '--epochs',
            '1',
            '--skip-test',
            '--project-root',
            str(tmp_path),
            '--run-id',
            'bilstm-webis',
            '--enriched-data',
            str(artifact),
        ]
    ) == 0
    saved = json.loads(
        (tmp_path / 'output/runs/bilstm-webis/metadata.json').read_text(encoding='utf-8')
    )
    assert saved['data']['provenance'] == metadata
    assert saved['data']['train_rows'] == len(train)
    assert saved['tokenization']['scheme'] == 'lowercase-regex-alnum'


@pytest.mark.parametrize(
    'options',
    [[], ['--track', 'b'], ['--track', 'c'], ['--track', 'a', '--language', 'deu']],
)
def test_enrichment_requires_english_track_a(tmp_path, monkeypatch, capsys, options):
    def forbidden(*args, **kwargs):
        pytest.fail('Unsupported enrichment must fail before dataset preparation')

    monkeypatch.setattr('emotion_detection.datasets.prepare_reference_dataset', forbidden)
    assert (
        main(
            [
                'train',
                'reference',
                '--prepare-data',
                '--enriched-data',
                str(tmp_path),
                *options,
            ]
        )
        == 2
    )
    assert '--enriched-data requires --track a --language eng' in capsys.readouterr().err


@pytest.mark.parametrize(
    ('old', 'new', 'message'),
    [
        ('webis-3,', 'unknown,', 'IDs do not cover the batch'),
        (',0,1,', ',0,2,', 'fear .* must be 0 or 1'),
        ('Third summary', '  DEV   Text  ', 'overlaps SemEval'),
        ('Third summary', 'another   original', 'overlaps SemEval or another addition'),
    ],
)
def test_invalid_rounds_do_not_publish(tmp_path, base, rounds, old, new, message):
    directory = rounds[1]
    source = directory / (
        'webis-round-02.csv' if old == 'Third summary' else 'resolved.csv'
    )
    source.write_text(
        source.read_text(encoding='utf-8').replace(old, new), encoding='utf-8'
    )
    artifact = tmp_path / 'enrichment'
    with pytest.raises(ValueError, match=message):
        webis.prepare_webis_enrichment(artifact, rounds, project_root=tmp_path)
    assert not artifact.exists()


def test_artifact_rejects_stale_base_tampering_and_overwrite(tmp_path, base, rounds):
    artifact = tmp_path / 'enrichment'
    assert webis.prepare_webis_enrichment(artifact, rounds, project_root=tmp_path) == 3
    with pytest.raises(FileExistsError):
        webis.prepare_webis_enrichment(artifact, rounds, project_root=tmp_path)

    revised = replace(
        base,
        metadata={
            **base.metadata,
            'prepared_fingerprints': {
                **base.metadata['prepared_fingerprints'],
                'dev': 'changed',
            },
        },
    )
    with pytest.raises(ValueError, match='different prepared dataset'):
        webis.append_webis_enrichment(revised, artifact)

    manifest = artifact / 'metadata.json'
    metadata = json.loads(manifest.read_text(encoding='utf-8'))
    metadata['fingerprint'] = 'mismatch'
    manifest.write_text(json.dumps(metadata), encoding='utf-8')
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        webis.append_webis_enrichment(base, artifact)
