from pathlib import Path

_ROOT_MARKER = "pyproject.toml"


def find_project_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        if (candidate / _ROOT_MARKER).is_file():
            return candidate
    return Path.cwd()

PROJECT_ROOT = find_project_root()