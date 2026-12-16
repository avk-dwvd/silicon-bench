"""Shared checks for user-supplied input and output paths."""

from pathlib import Path


def require_distinct_paths(*paths: Path) -> None:
    """Reject paths naming the same file, including symlinks and hard links."""
    normalized = [path.expanduser().resolve() for path in paths]
    for index, path in enumerate(normalized):
        for previous in normalized[:index]:
            if path == previous:
                raise ValueError("input and output paths must refer to different files")
            try:
                if path.samefile(previous):
                    raise ValueError(
                        "input and output paths must refer to different files"
                    )
            except FileNotFoundError:
                pass
