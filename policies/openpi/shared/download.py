# Adapted for the bimanual policy experiments from the openpi project.
"""Resolve explicitly supplied local assets. No network downloads."""

from pathlib import Path


def maybe_download(url):
    path = Path(url).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    return path
