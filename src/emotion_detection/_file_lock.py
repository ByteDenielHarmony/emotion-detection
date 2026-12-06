"""Nonblocking, process-scoped locks for files shared by CLI commands."""

import errno
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def exclusive_file_lock(path: Path):
    """Lock a stable file until the handle closes; raise on contention."""
    # Keep the file so all processes continue to lock the same inode.
    with path.open("ab") as lock:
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
            raise BlockingIOError(f"Another process holds {path}") from error
        yield
