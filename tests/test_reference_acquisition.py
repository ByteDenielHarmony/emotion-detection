"""Reference manifests and verified acquisition using synthetic files."""

import hashlib
import io
import json
from dataclasses import FrozenInstanceError, replace
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest

from emotion_detection.datasets import acquisition
from emotion_detection.datasets.sources import (
    AFRIKAANS_LABELS,
    DEFAULT_RELEASE,
    ENGLISH_LABELS,
    OFFICIAL_REVISION,
    SIX_LABELS,
    TrackALanguageSpec,
    available_reference_languages,
    get_reference_sources,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No real network in reference data tests")

    monkeypatch.setattr(acquisition, "urlopen", forbidden)
    monkeypatch.setattr(acquisition.time, "sleep", lambda _: None)


@pytest.fixture
def csv_source():
    payload = b"id,text,anger,fear,joy,sadness,surprise\n001,NA,0,0,1,0,0\n"
    source = replace(
        get_reference_sources()[0], sha256=hashlib.sha256(payload).hexdigest()
    )
    return source, payload


@pytest.mark.parametrize("language", available_reference_languages())
def test_explicit_manifest_pins_complete_track_a(language):
    labels = {"eng": ENGLISH_LABELS, "afr": AFRIKAANS_LABELS}.get(language, SIX_LABELS)
    sources = get_reference_sources("a", language)
    assert [s.split for s in sources] == ["train", "dev", "test"]
    assert len({s.relative_path for s in sources}) == 3
    for source in sources:
        assert source.release == DEFAULT_RELEASE
        assert source.revision == OFFICIAL_REVISION
        assert source.label_names == labels
        assert OFFICIAL_REVISION in source.url
        assert source.language == language
        assert len(source.sha256) == 64
        assert "huggingface" not in source.url


def test_track_a_availability_matches_the_verified_release():
    assert available_reference_languages() == (
        "afr",
        "amh",
        "arq",
        "ary",
        "chn",
        "deu",
        "eng",
        "esp",
        "hau",
        "hin",
        "ibo",
        "kin",
        "mar",
        "orm",
        "pcm",
        "ptbr",
        "ptmz",
        "ron",
        "rus",
        "som",
        "sun",
        "swa",
        "swe",
        "tat",
        "tir",
        "ukr",
        "vmw",
        "yor",
    )
    assert (
        len(
            {
                source.relative_path
                for language in available_reference_languages()
                for source in get_reference_sources("a", language)
            }
        )
        == 84
    )


def test_registry_refactor_preserves_all_public_source_metadata():
    # Frozen before consolidating hashes/schemas: covers every field, ordered
    # label list and split of all 84 SourceSpecs, not only digest string lengths.
    manifest = {
        language: [source.metadata() for source in get_reference_sources("a", language)]
        for language in available_reference_languages()
    }
    encoded = json.dumps(
        manifest,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    assert hashlib.sha256(encoded).hexdigest() == (
        "6d5a716aa350f9e4d1d7bde7dc1973480c1259dc8637386b53b1a3cc033a95b6"
    )


@pytest.mark.parametrize("labels", [(), ("joy", "joy"), ("unknown",), ["joy"]])
def test_language_registration_rejects_invalid_schemas(labels):
    with pytest.raises(ValueError, match="Language schema"):
        TrackALanguageSpec(labels, "0" * 64, "1" * 64, "2" * 64)


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_language_registration_rejects_invalid_split_hashes(split):
    fields = {f"{name}_sha256": "0" * 64 for name in ("train", "dev", "test")}
    fields[f"{split}_sha256"] = "not-a-sha256"
    with pytest.raises(ValueError, match=f"Invalid SHA-256 for Track A {split}"):
        TrackALanguageSpec(ENGLISH_LABELS, **fields)


@pytest.mark.parametrize(
    "field", ["label_names", "train_sha256", "dev_sha256", "test_sha256"]
)
def test_language_registration_is_immutable(field):
    specification = TrackALanguageSpec(ENGLISH_LABELS, "0" * 64, "1" * 64, "2" * 64)
    with pytest.raises(FrozenInstanceError):
        setattr(specification, field, None)


def test_language_registration_requires_all_three_track_a_splits():
    with pytest.raises(TypeError):
        TrackALanguageSpec(ENGLISH_LABELS, train_sha256="0" * 64, dev_sha256="1" * 64)


@pytest.mark.parametrize("language", ["ind", "jav", "xho", "zul"])
def test_track_c_only_languages_are_not_claimed_as_track_a(language):
    with pytest.raises(ValueError, match="Unsupported Track A language"):
        get_reference_sources("a", language)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"track": "b", "language": "afr"},
        {"track": "c", "language": "unknown"},
        {"language": "unknown"},
        {"release": "main"},
    ],
)
def test_unregistered_tracks_languages_and_releases_fail_explicitly(kwargs):
    with pytest.raises(ValueError):
        get_reference_sources(**kwargs)


@pytest.mark.parametrize(
    "path", ["../file.csv", "/file.csv", "C:/file.csv", "a\\file.csv"]
)
def test_manifest_rejects_unsafe_paths(path):
    with pytest.raises(ValueError):
        replace(get_reference_sources()[0], relative_path=path)


def test_manifest_rejects_a_moving_revision():
    with pytest.raises(ValueError, match="pinned commit"):
        replace(get_reference_sources()[0], revision="main")


def test_csv_preserves_literal_text_and_leading_zero_ids(csv_source, tmp_path):
    source, payload = csv_source
    path = tmp_path / "train.csv"
    path.write_bytes(payload)
    acquisition.verify_source(path, source)
    frame = acquisition.read_source(path, source)
    assert frame.iloc[0]["id"] == "001"
    assert frame.iloc[0]["text"] == "NA"


def test_parquet_format_is_verified_too(csv_source, tmp_path):
    source, _ = csv_source
    frame = pd.DataFrame(
        {"id": ["a"], "text": ["TEXT"], **{name: [0] for name in ENGLISH_LABELS}}
    )
    path = tmp_path / "train.parquet"
    frame.to_parquet(path, index=False)
    source = replace(
        source,
        file_format="parquet",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    acquisition.verify_source(path, source)
    pd.testing.assert_frame_equal(acquisition.read_source(path, source), frame)


def test_existing_file_uses_no_network_and_is_never_overwritten(csv_source, tmp_path):
    source, payload = csv_source
    path = tmp_path / source.relative_path
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    acquisition.acquire_sources([source], tmp_path, interactive=False)
    path.write_bytes(b"different user data")
    with pytest.raises(acquisition.AcquisitionError, match="rerun"):
        acquisition.acquire_sources([source], tmp_path, interactive=False)
    assert path.read_bytes() == b"different user data"


def test_csv_download_checks_hash_before_publication(csv_source, tmp_path, monkeypatch):
    source, payload = csv_source
    monkeypatch.setattr(acquisition, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    acquisition.acquire_sources([source], tmp_path, interactive=False)
    assert (tmp_path / source.relative_path).read_bytes() == payload
    assert not list(tmp_path.rglob("*.part"))


def test_incorrect_download_is_rejected_and_partial_is_removed(
    csv_source, tmp_path, monkeypatch
):
    source, _ = csv_source
    monkeypatch.setattr(
        acquisition, "urlopen", lambda *a, **kw: io.BytesIO(b"wrong version")
    )
    with pytest.raises(acquisition.AcquisitionError, match="Checksum mismatch"):
        acquisition.download_source(source, tmp_path / "train.csv")
    assert not (tmp_path / "train.csv").exists()
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("status,attempts", [(404, 1), (403, 1), (503, 3), (429, 3)])
def test_http_failures_have_bounded_retries(
    csv_source, tmp_path, monkeypatch, status, attempts
):
    source, _ = csv_source
    calls = []

    def unavailable(request, **kwargs):
        calls.append(request.full_url)
        raise HTTPError(request.full_url, status, "unavailable", {}, None)

    monkeypatch.setattr(acquisition, "urlopen", unavailable)
    with pytest.raises(acquisition.AcquisitionError, match=f"HTTP {status}"):
        acquisition.download_source(source, tmp_path / "train.csv")
    assert len(calls) == attempts


def test_manual_recovery_verifies_replacement_and_resumes(
    csv_source, tmp_path, monkeypatch
):
    source, payload = csv_source
    calls, prompts = [], []

    def unavailable(*args, **kwargs):
        calls.append(1)
        raise URLError("offline")

    def supply(prompt):
        prompts.append(prompt)
        (tmp_path / source.relative_path).write_bytes(
            b"invalid" if len(prompts) == 1 else payload
        )
        return ""

    monkeypatch.setattr(acquisition, "urlopen", unavailable)
    monkeypatch.setattr("builtins.input", supply)
    acquisition.acquire_sources([source], tmp_path, interactive=True)
    assert len(calls) == 3 and len(prompts) == 2
    acquisition.verify_source(tmp_path / source.relative_path, source)


def test_noninteractive_failure_reports_manual_path(
    csv_source, tmp_path, monkeypatch, capsys
):
    source, _ = csv_source
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *a, **kw: (_ for _ in ()).throw(URLError("offline")),
    )
    with pytest.raises(acquisition.AcquisitionError, match="rerun"):
        acquisition.acquire_sources([source], tmp_path, interactive=False)
    error = capsys.readouterr().err
    assert str(tmp_path / source.relative_path) in error
    assert source.revision in error and source.sha256 in error


def test_unexpected_input_is_rejected(csv_source, tmp_path):
    source, payload = csv_source
    path = tmp_path / source.relative_path
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    (path.parent / "other-release.csv").write_bytes(payload)
    with pytest.raises(
        acquisition.AcquisitionError, match="Unexpected reference input"
    ):
        acquisition.acquire_sources([source], tmp_path, interactive=False)


def test_duplicate_csv_headers_are_not_silently_renamed(csv_source, tmp_path):
    source, _ = csv_source
    payload = b"id,text,anger,anger\na,T,0,1\n"
    path = tmp_path / "bad.csv"
    path.write_bytes(payload)
    source = replace(source, sha256=hashlib.sha256(payload).hexdigest())
    with pytest.raises(acquisition.AcquisitionError, match="Duplicate CSV"):
        acquisition.verify_source(path, source)


def test_interrupted_reference_download_removes_temporary_file(
    csv_source, tmp_path, monkeypatch
):
    source, payload = csv_source

    class BrokenResponse(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise ConnectionResetError("connection lost")
            return super().read(5)

    monkeypatch.setattr(
        acquisition, "urlopen", lambda *a, **kw: BrokenResponse(payload)
    )
    with pytest.raises(acquisition.AcquisitionError, match="connection lost"):
        acquisition.download_source(source, tmp_path / "train.csv")
    assert not (tmp_path / "train.csv").exists()
    assert not list(tmp_path.glob("*.part"))


def test_concurrently_supplied_reference_file_is_not_overwritten(
    csv_source, tmp_path, monkeypatch
):
    source, payload = csv_source
    destination = tmp_path / "train.csv"

    def response(*args, **kwargs):
        destination.write_bytes(b"user data")
        return io.BytesIO(payload)

    monkeypatch.setattr(acquisition, "urlopen", response)
    with pytest.raises(acquisition.AcquisitionError, match="Checksum mismatch"):
        acquisition.download_source(source, destination)
    assert destination.read_bytes() == b"user data"
    assert not list(tmp_path.glob("*.part"))


def test_reference_acquisition_resumes_and_preserves_completed_files(
    csv_source, tmp_path, monkeypatch
):
    source, payload = csv_source
    second = replace(source, split="dev", relative_path="track_a/eng/dev.csv")
    completed = tmp_path / source.relative_path
    completed.parent.mkdir(parents=True)
    completed.write_bytes(payload)

    def unavailable(*args, **kwargs):
        raise URLError("offline")

    monkeypatch.setattr(acquisition, "urlopen", unavailable)
    monkeypatch.setattr("builtins.input", lambda prompt: "q")
    with pytest.raises(acquisition.AcquisitionError, match="Existing files were kept"):
        acquisition.acquire_sources([source, second], tmp_path, interactive=True)
    assert completed.read_bytes() == payload
    calls = []

    def recovered(request, **kwargs):
        calls.append(request.full_url)
        return io.BytesIO(payload)

    monkeypatch.setattr(acquisition, "urlopen", recovered)
    acquisition.acquire_sources([source, second], tmp_path, interactive=False)
    assert len(calls) == 1
    assert completed.read_bytes() == payload


class DownloadResponse(io.BytesIO):
    def __init__(self, payload, status=200, content_range=None):
        super().__init__(payload)
        self.status = status
        self.headers = {"Content-Range": content_range} if content_range else {}


@pytest.fixture
def resumable_archive(tmp_path):
    from emotion_detection.datasets.download import _WEBIS_SOURCE

    payload = b"synthetic Webis archive"
    source = replace(
        _WEBIS_SOURCE,
        sha256=hashlib.sha256(payload).hexdigest(),
        resume_size=len(payload),
    )
    destination = tmp_path / source.relative_path
    partial = destination.with_name(f"{destination.name}.part")
    return source, payload, destination, partial


@pytest.mark.parametrize("interrupt", [ConnectionResetError, KeyboardInterrupt])
def test_webis_keeps_partial_for_the_next_run(
    resumable_archive, monkeypatch, interrupt
):
    source, payload, destination, partial = resumable_archive
    offset = 8

    class InterruptedResponse(DownloadResponse):
        def read(self, size=-1):
            if self.tell():
                raise interrupt("transfer interrupted")
            return super().read(offset)

    monkeypatch.setattr(
        acquisition, "urlopen", lambda *a, **k: InterruptedResponse(payload)
    )
    expected_error = (
        KeyboardInterrupt
        if interrupt is KeyboardInterrupt
        else acquisition.AcquisitionError
    )
    with pytest.raises(expected_error):
        acquisition.download_source(source, destination, attempts=1)
    assert partial.read_bytes() == payload[:offset]
    assert not destination.exists()

    def resumed(request, **kwargs):
        assert request.get_header("Range") == f"bytes={offset}-"
        size = len(payload)
        return DownloadResponse(
            payload[offset:], 206, f"bytes {offset}-{size - 1}/{size}"
        )

    monkeypatch.setattr(acquisition, "urlopen", resumed)
    acquisition.download_source(source, destination)
    assert destination.read_bytes() == payload
    assert not partial.exists()


def test_webis_restarts_if_the_server_ignores_range(resumable_archive, monkeypatch):
    source, payload, destination, partial = resumable_archive
    partial.write_bytes(b"old")

    def full_response(request, **kwargs):
        assert request.get_header("Range") == "bytes=3-"
        return DownloadResponse(payload)

    monkeypatch.setattr(acquisition, "urlopen", full_response)
    acquisition.download_source(source, destination)
    assert destination.read_bytes() == payload
    assert not partial.exists()


def test_webis_rejects_mismatched_response_range(resumable_archive, monkeypatch):
    source, payload, destination, partial = resumable_archive
    partial.write_bytes(payload[:3])
    size = len(payload)
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *a, **k: DownloadResponse(
            payload[4:], 206, f"bytes 4-{size - 1}/{size}"
        ),
    )
    with pytest.raises(acquisition.AcquisitionError, match="Unexpected response"):
        acquisition.download_source(source, destination, attempts=1)
    assert partial.read_bytes() == payload[:3]
    assert not destination.exists()


def test_webis_retries_from_zero_after_a_resumed_checksum_failure(
    resumable_archive, monkeypatch
):
    source, payload, destination, partial = resumable_archive
    partial.write_bytes(b"bad")
    ranges = []

    def respond(request, **kwargs):
        ranges.append(request.get_header("Range"))
        if ranges[-1] is not None:
            size = len(payload)
            return DownloadResponse(payload[3:], 206, f"bytes 3-{size - 1}/{size}")
        return DownloadResponse(payload)

    monkeypatch.setattr(acquisition, "urlopen", respond)
    acquisition.download_source(source, destination)
    assert ranges == ["bytes=3-", None]
    assert destination.read_bytes() == payload
    assert not partial.exists()


def test_webis_rejects_a_concurrent_writer(resumable_archive):
    source, payload, destination, partial = resumable_archive
    partial.write_bytes(payload[:3])
    with (
        acquisition._lock_partial_download(partial),
        pytest.raises(acquisition.AcquisitionError, match="Another process"),
    ):
        acquisition.download_source(source, destination)
    assert partial.read_bytes() == payload[:3]
    assert not destination.exists()
