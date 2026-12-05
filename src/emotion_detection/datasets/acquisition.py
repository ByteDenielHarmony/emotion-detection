"""Verified acquisition for reference datasets and supplemental raw files.

Uses the same verified-temporary-download/manual-fallback approach as the legacy
joint pipeline, which remains untouched. This module has no model dependency.
"""

import csv
import errno
import hashlib
import os
import ssl
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow

from emotion_detection.datasets.sources import SourceSpec

_USER_AGENT = "emotion-detection/0.1.0"
_DOWNLOAD_CHUNK_SIZE = 64 * 1024


class AcquisitionError(Exception):
    """Expected acquisition failure suitable for a concise CLI message."""


class _ChecksumMismatch(AcquisitionError):
    """The downloaded bytes do not match the pinned source."""


@dataclass(frozen=True)
class RawSource:
    """Pinned file verified by checksum without parsing its contents."""

    label: str
    release: str
    repository: str
    revision: str
    url: str
    relative_path: str
    sha256: str
    resume_size: int | None = None


def read_source(path: Path, source: SourceSpec) -> pd.DataFrame:
    if source.file_format == "csv":
        # Preserve literal strings such as NA/NULL and leading zeros in IDs.
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        if len(header) != len(set(header)):
            raise AcquisitionError(f"Duplicate CSV column names: {path}")
        return pd.read_csv(
            path,
            dtype={"id": str, "text": str},
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    return pd.read_parquet(path)


def verify_source(path: Path, source: SourceSpec | RawSource) -> None:
    try:
        if not path.is_file():
            raise AcquisitionError(
                f"Required file is missing or not a regular file: {path}"
            )
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != source.sha256:
            raise _ChecksumMismatch(
                f"Checksum mismatch for {source.label}: expected {source.sha256}; got {digest}"
            )
        if isinstance(source, SourceSpec):
            frame = read_source(path, source)
            missing = {"id", "text", *source.label_names} - set(frame.columns)
            if missing:
                raise AcquisitionError(
                    f"Missing required columns in {path}: {sorted(missing)}"
                )
    except (OSError, ValueError, pyarrow.ArrowException) as error:
        raise AcquisitionError(f"Cannot read {path}: {error}") from error


@contextmanager
def _lock_partial_download(partial: Path):
    lock_path = partial.with_name(f"{partial.name}.lock")
    # Keep the lock file: removing it could let two processes lock different files.
    # Closing the handle releases the OS lock, including after process exit.
    with lock_path.open("ab") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise AcquisitionError(
                f"Another process is downloading to {partial}; rerun when it finishes."
            ) from error
        yield


def _download_resumable(source: RawSource, partial: Path, size: int, timeout: int):
    if partial.is_symlink() or (partial.exists() and not partial.is_file()):
        raise AcquisitionError(f"Partial download is not a regular file: {partial}")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        partial.unlink()
        offset = 0
    if offset == size:
        return

    headers = {"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
        print(f"[INFO] Resuming {source.label} at byte {offset} of {size}", flush=True)

    with urlopen(Request(source.url, headers=headers), timeout=timeout) as response:
        if response.status == 200:
            # A server ignoring Range sent the full file. Start over, not append.
            offset = 0
        elif not (
            response.status == 206
            and offset
            and response.headers.get("Content-Range")
            == f"bytes {offset}-{size - 1}/{size}"
        ):
            raise AcquisitionError(
                f"Unexpected response for {source.label}: HTTP {response.status}, "
                f"Content-Range {response.headers.get('Content-Range')!r}"
            )
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise AcquisitionError(f"Unexpected content encoding for {source.label}")

        remaining = size - offset
        with partial.open("ab" if offset else "wb") as stream:
            while chunk := response.read(_DOWNLOAD_CHUNK_SIZE):
                if len(chunk) > remaining:
                    stream.truncate(offset)
                    raise AcquisitionError(f"Unexpected extra bytes for {source.label}")
                stream.write(chunk)
                remaining -= len(chunk)
        if remaining:
            raise AcquisitionError(
                f"Incomplete download for {source.label}: saved {size - remaining} of {size} bytes"
            )


def _download_with_retries(source, destination, attempts, timeout, *, partial=None):
    reason = "download failed"
    for attempt in range(1, attempts + 1):
        temporary = None
        retryable = True
        print(
            f"[INFO] Downloading {source.label} (attempt {attempt}/{attempts})",
            flush=True,
        )
        try:
            if partial is None:
                with (
                    urlopen(
                        Request(source.url, headers={"User-Agent": _USER_AGENT}),
                        timeout=timeout,
                    ) as response,
                    tempfile.NamedTemporaryFile(
                        dir=destination.parent,
                        prefix=f".{destination.name}.",
                        suffix=".part",
                        delete=False,
                    ) as stream,
                ):
                    temporary = Path(stream.name)
                    while chunk := response.read(_DOWNLOAD_CHUNK_SIZE):
                        stream.write(chunk)
                candidate = temporary
            else:
                _download_resumable(source, partial, source.resume_size, timeout)
                candidate = partial
            try:
                verify_source(candidate, source)
            except _ChecksumMismatch:
                if partial is not None:
                    partial.unlink()
                raise
            try:
                os.link(candidate, destination)
            except FileExistsError:
                verify_source(destination, source)
            if partial is not None:
                partial.unlink()
            print(f"[OK] Downloaded and verified {source.label}", flush=True)
            return
        except HTTPError as error:
            reason = f"HTTP {error.code}: {error.reason}"
            retryable = error.code in (408, 429) or 500 <= error.code < 600
            error.close()
        except URLError as error:
            reason = f"Network error: {error.reason}"
        except (
            TimeoutError,
            ConnectionError,
            HTTPException,
            ssl.SSLError,
            AcquisitionError,
        ) as error:
            reason = str(error)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        if not retryable or attempt == attempts:
            break
        print(f"[WARNING] {source.label}: {reason}. Retrying...", file=sys.stderr)
        time.sleep(attempt)
    raise AcquisitionError(f"Unable to download {source.label}: {reason}")


def download_source(
    source: SourceSpec | RawSource, destination: Path, *, attempts=3, timeout=30
):
    if destination.exists() or destination.is_symlink():
        verify_source(destination, source)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(source, RawSource) and source.resume_size is not None:
        partial = destination.with_name(f"{destination.name}.part")
        with _lock_partial_download(partial):
            if destination.exists() or destination.is_symlink():
                verify_source(destination, source)
                return
            _download_with_retries(
                source, destination, attempts, timeout, partial=partial
            )
    else:
        _download_with_retries(source, destination, attempts, timeout)


def validate_layout(sources, root: Path):
    expected = {root / source.relative_path for source in sources}
    for parent in {path.parent for path in expected}:
        if parent.exists():
            for path in parent.iterdir():
                if (
                    path.is_file()
                    and path.suffix in {".csv", ".parquet"}
                    and path not in expected
                ):
                    raise AcquisitionError(
                        f"Unexpected reference input: {path}. Move it aside; releases must not be mixed."
                    )


def acquire_sources(sources, root: Path, *, interactive=None):
    """Verify all selected files, acquiring only missing ones. Never replace raw data."""
    sources = tuple(sources)
    if not sources or len({s.relative_path for s in sources}) != len(sources):
        raise ValueError("Acquisition needs nonempty, unique source destinations")
    if len({s.release for s in sources}) != 1:
        raise ValueError("Do not mix source releases")
    root = Path(root).resolve()
    interactive = sys.stdin.isatty() if interactive is None else interactive
    reference_sources = tuple(s for s in sources if isinstance(s, SourceSpec))
    validate_layout(reference_sources, root)
    pending = []
    for source in sources:
        path = root / source.relative_path
        try:
            if path.exists() or path.is_symlink():
                verify_source(path, source)
                print(f"[OK] Using verified local file: {source.label}", flush=True)
            else:
                download_source(source, path)
        except AcquisitionError as error:
            pending.append((source, str(error)))
    while pending:
        for source, reason in pending:
            print(
                f"\n[ERROR] {source.label}: {reason}\nRepository: {source.repository}\n"
                f"Revision: {source.revision}\nSource: {source.url}\nSHA-256: {source.sha256}\n"
                f"Find this file manually and place it at:\n{root / source.relative_path}\n"
                "Existing files have not been overwritten. Move an invalid file aside before replacing it.",
                file=sys.stderr,
            )
        if not interactive:
            raise AcquisitionError(
                "Inputs are not ready. Place the files at the paths above and rerun the same command to resume."
            )
        try:
            answer = input(
                "Press Enter after placing the files to check again, or q to exit: "
            )
        except EOFError:
            answer = "q"
        if answer.strip().lower() in {"q", "quit", "exit"}:
            raise AcquisitionError(
                "Stopped. Existing files were kept; rerun the same command to resume."
            )
        remaining = []
        for source, _ in pending:
            try:
                verify_source(root / source.relative_path, source)
            except AcquisitionError as error:
                remaining.append((source, str(error)))
        pending = remaining
    validate_layout(reference_sources, root)
