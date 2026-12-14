"""Durable file publication without importing model dependencies."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_file(path, write):
    """Publish a complete file with an atomic replace in its destination directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode='wb', dir=destination.parent, prefix=f'.{destination.name}.tmp-',
                                delete=False) as handle:
            temporary = Path(handle.name)
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            directory = os.open(destination.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except (AttributeError, OSError):
            # Directory fsync is not supported on all platforms/filesystems.
            pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
