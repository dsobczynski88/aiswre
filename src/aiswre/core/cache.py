"""Disk cache for LLM node results.

One immutable JSON file per write. A read takes the newest match, so the history
of every node result stays on disk and a failed run can be removed without
touching an earlier good one.

Layout::

    {cache_dir}/{entity_id}/{prompt_set}/{node}_{prompt_version}_{run_token_}{timestamp}.json

The prompt version is part of the key. A new version folder is a new key, and an
old result is never served for a new prompt. The run token is omitted when no run
folder is bound.
"""
import glob
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from aiswre.core.run_context import get_current_run_dir

logger = logging.getLogger(__name__)

TIMESTAMP_FORMAT = "%Y_%m_%d_%H_%M_%S_%f"
_TS_RE = re.compile(r"_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{6})$")
_MAX_TIMESTAMP_BUMPS = 1000


def _sanitize(value: str) -> str:
    return re.sub(r"[^\w\-]", "_", value)


def _parse_timestamp(path: Path) -> Optional[datetime]:
    match = _TS_RE.search(path.stem)
    if not match:
        return None
    return datetime.strptime(match.group(1), TIMESTAMP_FORMAT)


def current_run_token() -> Optional[str]:
    """The active run folder's name, embedded in filenames so a purge can be run-scoped."""
    run_dir = get_current_run_dir()
    return _sanitize(run_dir.name) if run_dir is not None else None


class ReviewCacheManager:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ public API

    @staticmethod
    def extract_prompt_version(template_path: str) -> str:
        """``'decomposer/v1.0.0/template.jinja2'`` -> ``'v1.0.0'``."""
        match = re.search(r"((?:[a-z][a-z0-9]*-)?v\d+\.\d+\.\d+)", template_path)
        return match.group(1) if match else "default"

    async def get(self, entity_id: str, node_name: str, prompt_version: str,
                  prompt_set: Optional[str] = None, same_run_only: bool = False) -> Optional[dict]:
        """Return ``{"result": ..., "meta": ...}`` or None on a miss.

        ``same_run_only`` (cache mode "off") restricts the read to files this run wrote,
        so a later item in the batch can reuse a shared entry an earlier item just
        computed, but nothing from a previous run is ever reused. With no run folder
        bound there is no "this run", so the read misses.
        """
        run_token = current_run_token()
        if same_run_only and run_token is None:
            return None

        path = self._newest_file(entity_id, node_name, prompt_version, prompt_set,
                                 run_token if same_run_only else None)
        if path is None:
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("cache: unreadable file %s — %s", path, exc)
            return None
        logger.info("cache HIT node=%s entity=%s file=%s", node_name, entity_id, path.name)
        return payload

    async def set(self, *, entity_id: str, node_name: str, prompt_version: str,
                  result_dict: Any, prompt_tokens: int, completion_tokens: int,
                  model: str, prompt_set: Optional[str] = None) -> Optional[Path]:
        payload = {
            "result": result_dict,
            "meta": {
                "entity_id": entity_id,
                "node": node_name,
                "prompt_version": prompt_version,
                "prompt_set": prompt_set,
                "run_token": current_run_token(),
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "ts": datetime.now(timezone.utc).isoformat(),
            },
        }
        raw = json.dumps(payload, indent=2, default=str)
        try:
            return self._write_new_file(raw, entity_id, node_name, prompt_version, prompt_set)
        except Exception as exc:
            logger.warning("cache: disk write failed — %s", exc)
            return None

    async def purge_run(self, entity_id: str, since: datetime,
                        prompt_set: Optional[str] = None) -> int:
        """Delete only the files this run wrote for an entity. Returns the count.

        An item whose review errored must never be reused, but earlier good runs,
        and concurrent runs of the same entity, must survive. With a run bound,
        files are matched by run token. With none bound (scripts, tests) it falls
        back to "written at or after ``since``".
        """
        target = self._entity_dir(entity_id, prompt_set)
        run_token = current_run_token()
        removed = 0
        if target.is_dir():
            for path in target.glob("*.json"):
                if run_token is not None:
                    if f"_{run_token}_" not in path.name:
                        continue
                else:
                    written = _parse_timestamp(path) or datetime.fromtimestamp(path.stat().st_mtime)
                    if written < since:
                        continue
                path.unlink(missing_ok=True)
                removed += 1
        if removed:
            logger.info("cache PURGE entity=%s removed=%d", entity_id, removed)
        return removed

    # ------------------------------------------------------------------ helpers

    def _entity_dir(self, entity_id: str, prompt_set: Optional[str]) -> Path:
        directory = self.cache_dir / _sanitize(entity_id)
        return directory / _sanitize(prompt_set) if prompt_set else directory

    @staticmethod
    def _file_prefix(node_name: str, prompt_version: str) -> str:
        return f"{_sanitize(node_name)}_{prompt_version}_"

    def _write_new_file(self, raw: str, entity_id: str, node_name: str,
                        prompt_version: str, prompt_set: Optional[str]) -> Path:
        """Create a new file exclusively; bump the timestamp by 1 µs on a name collision.

        Two writes in the same clock tick (common on Windows) would otherwise share a
        name and the second would overwrite the first.
        """
        directory = self._entity_dir(entity_id, prompt_set)
        directory.mkdir(parents=True, exist_ok=True)
        run_token = current_run_token()
        run_part = f"{run_token}_" if run_token else ""
        stamp = datetime.now()
        for _ in range(_MAX_TIMESTAMP_BUMPS):
            name = f"{self._file_prefix(node_name, prompt_version)}{run_part}{stamp.strftime(TIMESTAMP_FORMAT)}.json"
            path = directory / name
            try:
                with open(path, "x", encoding="utf-8") as fh:
                    fh.write(raw)
                return path
            except FileExistsError:
                stamp += timedelta(microseconds=1)
        raise FileExistsError(f"no free cache filename in {directory}")

    def _newest_file(self, entity_id: str, node_name: str, prompt_version: str,
                     prompt_set: Optional[str], run_token: Optional[str]) -> Optional[Path]:
        directory = self._entity_dir(entity_id, prompt_set)
        pattern = str(directory / f"{self._file_prefix(node_name, prompt_version)}*.json")
        candidates = [Path(p) for p in glob.glob(pattern)]
        if run_token is not None:
            candidates = [p for p in candidates if f"_{run_token}_" in p.name]
        if not candidates:
            return None
        return max(candidates, key=lambda p: _parse_timestamp(p) or datetime.min)
