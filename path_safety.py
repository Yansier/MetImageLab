"""Read-only source boundary and exclusive/atomic local artifact writes."""

import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
SOURCE_ROOT = WORKSPACE.parent / "20261117telegramgame/PG/PG/game/game_zh/WEBP"
EN_SOURCE_ROOT = SOURCE_ROOT.parents[1] / "game_en/WEBP"


def overlaps(first: Path, second: Path) -> bool:
    return first.is_relative_to(second) or second.is_relative_to(first)


def writable(path: Path, *, read_roots=()) -> Path:
    absolute = Path(os.path.abspath(path))
    for component in (*absolute.parents, absolute):
        if component.name and (
            component.is_reserved() or ":" in component.name or component.name.endswith((" ", "."))
        ):
            raise ValueError(f"Unsafe Windows path: {component}")
        try:
            metadata = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Write through a link or reparse point is prohibited: {component}")
    resolved = absolute.resolve()
    if (
        resolved == WORKSPACE
        or not resolved.is_relative_to(WORKSPACE)
        or resolved.is_relative_to(WORKSPACE / ".git")
        or overlaps(resolved, SOURCE_ROOT.resolve())
        or overlaps(resolved, EN_SOURCE_ROOT.resolve())
        or any(overlaps(resolved, root.resolve()) for root in read_roots)
    ):
        raise ValueError(f"Write path overlaps a protected path or is outside the workspace: {resolved}")
    return resolved


def validate_run_paths(input_path: Path, output: Path, reports: Path) -> tuple[Path, Path, Path]:
    source = input_path.resolve(strict=True)
    output = writable(output, read_roots=(source,))
    reports = writable(reports, read_roots=(source, output))
    return source, output, reports


def check_destination(path: Path, overwrite: bool = False) -> Path:
    path = writable(path)
    if path.exists():
        if not path.is_file() or path.stat().st_nlink > 1:
            raise ValueError(f"Destination is not a regular, unshared file: {path}")
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {path}")
    return path


@contextmanager
def artifact(path: Path, *, overwrite: bool = False, encoding: str | None = None):
    """Stage beside the destination, then publish atomically on Windows."""
    path = check_destination(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".phase1-", delete=False,
        mode="w" if encoding else "wb", encoding=encoding, newline="" if encoding else None,
    ) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.close()
            path = check_destination(path, overwrite)
            if overwrite:
                os.replace(temporary, path)
            elif os.name == "nt":
                temporary.rename(path)  # Windows rename fails if the destination exists.
            else:
                os.link(temporary, path)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)


def save_png(image, path: Path, overwrite: bool = False) -> None:
    with artifact(path, overwrite=overwrite) as handle:
        image.save(handle, format="PNG")
