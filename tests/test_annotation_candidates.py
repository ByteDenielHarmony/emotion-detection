"""Exercise label agreement, provenance, and failure handling for training packs."""

import json
from io import BytesIO, StringIO
from itertools import combinations
from pathlib import Path
from urllib.request import Request

import pandas as pd
import pytest

from emotion_detection.datasets import annotation_candidates
from emotion_detection.datasets.annotation_candidates import (
    Judgment,
    ordered_candidates,
    write_pack,
)
from emotion_detection.datasets.reference_types import ReferenceDataset
from emotion_detection.datasets.sources import ENGLISH_LABELS


def _row(sample_id: str, text: str, *positive: str) -> dict[str, str | int]:
    return {
        'id': sample_id,
        'text': text,
        **{emotion: int(emotion in positive) for emotion in ENGLISH_LABELS},
    }


def test_pack_replaces_rejected_items_and_preserves_original_labels() -> None:
    rows = [
        _row(f'{emotion}-{i}', f'Example for {emotion} with number {i}.', emotion)
        for emotion in ENGLISH_LABELS
        for i in range(6)
    ]
    rows.extend(
        _row(f'{a}-{b}-{i}', f'Example combining {a} and {b} number {i}.', a, b)
        for a, b in combinations(ENGLISH_LABELS, 2)
        for i in range(3)
    )
    rows.extend(
        _row(f'none-{i}', f'Factual statement without emotion number {i}.')
        for i in range(5)
    )
    rows.extend(
        [
            _row('conflict-a', 'Same text with conflicting gold labels.', 'anger'),
            _row('conflict-b', 'SAME text with   conflicting gold labels.', 'fear'),
            _row('z-duplicate', 'EXAMPLE for anger with   number 0.', 'anger'),
            _row('overlap-dev', 'Text also found in the development split.', 'joy'),
            _row('overlap-test', 'Text also found in the test split.', 'sadness'),
        ]
    )
    dataset = ReferenceDataset(
        train=pd.DataFrame(rows),
        dev=pd.DataFrame([_row('dev', 'Text also found in the DEVELOPMENT split.')]),
        test=pd.DataFrame([_row('test', 'Text also found in the   TEST split.')]),
        label_names=ENGLISH_LABELS,
        metadata={},
    )

    candidates = ordered_candidates(dataset, seed=42)
    assert candidates == ordered_candidates(dataset, seed=42)
    assert {item.id for item in candidates}.isdisjoint(
        {'conflict-a', 'conflict-b', 'z-duplicate', 'overlap-dev', 'overlap-test'}
    )
    labels = {item.text: item.labels for item in candidates}
    first = next(item for item in candidates if item.labels == {'joy', 'surprise'})
    candidates.remove(first)
    candidates.insert(0, first)

    def judge(text: str) -> Judgment:
        if text == first.text:
            return Judgment(frozenset({'joy'}), 'Only joy is clear.')
        return Judgment(labels[text], 'An explanation.')

    stream = StringIO()
    assert write_pack(candidates, judge, stream) > 50
    stream.seek(0)
    draft = pd.read_csv(stream)
    assert draft['kind'].value_counts().to_dict() == {'practice': 35, 'example': 15}
    assert draft['id'].is_unique
    assert set(draft['explanation']) == {'An explanation.'}
    assert first.id not in set(draft['id'])
    actual = draft.set_index('id').filter(items=['text', *ENGLISH_LABELS])
    expected = dataset.train.set_index('id').loc[actual.index]
    pd.testing.assert_frame_equal(actual, expected)

    label_counts = draft[list(ENGLISH_LABELS)].sum(axis=1)
    for kind, singles, mixed in [('example', 2, 1), ('practice', 4, 2)]:
        group = draft.loc[draft['kind'].eq(kind)]
        for emotion in ENGLISH_LABELS:
            focused = group.loc[group['focus'].eq(emotion)]
            assert focused[emotion].eq(1).all()
            counts = label_counts.loc[focused.index]
            assert counts.eq(1).sum() == singles
            assert counts.gt(1).sum() == mixed
    assert label_counts.eq(0).sum() == 5
    assert draft.loc[label_counts.eq(0), 'kind'].eq('practice').all()


def test_failed_screening_keeps_accepted_rows_in_a_partial_file(tmp_path: Path) -> None:
    output = tmp_path / 'pack.csv'
    anger = frozenset({'anger'})
    candidate = annotation_candidates.Candidate('one', 'I was so angry.', anger)
    with pytest.raises(ValueError, match='Only 1/2 example items passed for anger'):
        annotation_candidates._save_pack(
            output, [candidate], lambda text: Judgment(anger, 'Anger is explicit.')
        )
    assert not output.exists()
    partial = pd.read_csv(tmp_path / 'pack.csv.partial')
    assert partial['id'].tolist() == ['one']
    assert partial['explanation'].tolist() == ['Anger is explicit.']


def test_judge_api_receives_only_the_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    text = 'I was horrified!'

    def respond(request: Request, *, timeout: int) -> BytesIO:
        assert request.full_url == 'http://localhost:8000/v1/chat/completions'
        assert timeout == 60
        assert isinstance(request.data, bytes)
        payload = json.loads(request.data)
        assert payload['model'] == 'test-judge'
        prompt = payload['messages'][0]['content']
        assert "Independently label only the speaker's emotion." in prompt
        assert json.loads(payload['messages'][1]['content']) == {'passage': text}
        content = json.dumps(
            {'labels': ['fear'], 'explanation': 'Horrified means scared.'}
        )
        response = {'choices': [{'message': {'content': content}}]}
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(annotation_candidates, 'urlopen', respond)
    decision = annotation_candidates.request_judgment(
        text, base_url='http://localhost:8000/v1', model='test-judge', api_key=None
    )
    assert decision == Judgment(frozenset({'fear'}), 'Horrified means scared.')
