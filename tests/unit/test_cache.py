"""ReviewCacheManager: keys, history, run scoping, purge."""
from datetime import datetime, timedelta

import pytest

from aiswre.core.cache import ReviewCacheManager
from aiswre.core.run_context import clear_current_run, start_new_run


@pytest.fixture
def cache_manager(tmp_path) -> ReviewCacheManager:
    return ReviewCacheManager(tmp_path / "cache")


@pytest.fixture(autouse=True)
def _no_run_bound():
    """Each test starts and ends with no run folder bound to the context."""
    clear_current_run()
    yield
    clear_current_run()


async def _put(cache, value, *, version="v1.0.0", prompt_set="setA", entity="REQ-1"):
    return await cache.set(entity_id=entity, node_name="decomposernode", prompt_version=version,
                           result_dict={"value": value}, prompt_tokens=10, completion_tokens=5,
                           model="fake", prompt_set=prompt_set)


async def test_round_trip_and_newest_wins(cache_manager):
    await _put(cache_manager, 1)
    await _put(cache_manager, 2)
    hit = await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setA")
    assert hit["result"] == {"value": 2}
    assert len(list(cache_manager.cache_dir.rglob("*.json"))) == 2  # history kept


async def test_prompt_version_and_set_are_part_of_the_key(cache_manager):
    await _put(cache_manager, 1)
    assert await cache_manager.get("REQ-1", "decomposernode", "v1.1.0", "setA") is None
    assert await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setB") is None


async def test_files_live_under_entity_and_prompt_set(cache_manager):
    path = await _put(cache_manager, 1)
    assert path.parent == cache_manager.cache_dir / "REQ-1" / "setA"
    assert path.name.startswith("decomposernode_v1.0.0_")


def test_extract_prompt_version():
    assert ReviewCacheManager.extract_prompt_version("decomposer/v1.2.3/template.jinja2") == "v1.2.3"
    assert ReviewCacheManager.extract_prompt_version("x/team-v2.0.0/template.jinja2") == "team-v2.0.0"


async def test_entity_id_is_a_legal_folder_name(cache_manager):
    path = await _put(cache_manager, 1, entity="REQ-1@Project")
    assert path.parent == cache_manager.cache_dir / "REQ-1_Project" / "setA"
    hit = await cache_manager.get("REQ-1@Project", "decomposernode", "v1.0.0", "setA")
    assert hit["result"] == {"value": 1}


async def test_same_run_only_sees_only_this_runs_writes(cache_manager, tmp_path):
    start_new_run(tmp_path / "logs")
    await _put(cache_manager, "first run")
    start_new_run(tmp_path / "logs")
    assert await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setA", same_run_only=True) is None
    await _put(cache_manager, "second run")
    hit = await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setA", same_run_only=True)
    assert hit["result"] == {"value": "second run"}


async def test_same_run_only_misses_when_no_run_is_bound(cache_manager):
    await _put(cache_manager, 1)
    assert await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setA", same_run_only=True) is None


async def test_purge_run_removes_only_this_runs_files(cache_manager, tmp_path):
    start_new_run(tmp_path / "logs")
    await _put(cache_manager, "good earlier run")
    start_new_run(tmp_path / "logs")
    await _put(cache_manager, "broken run")
    removed = await cache_manager.purge_run("REQ-1", datetime.now(), "setA")
    assert removed == 1
    hit = await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setA")
    assert hit["result"] == {"value": "good earlier run"}


async def test_purge_without_a_run_removes_files_written_since(cache_manager):
    await _put(cache_manager, "keep")
    cutoff = datetime.now() + timedelta(seconds=1)
    removed = await cache_manager.purge_run("REQ-1", cutoff, "setA")
    assert removed == 0
    assert await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setA") is not None

    removed = await cache_manager.purge_run("REQ-1", datetime.min, "setA")
    assert removed == 1
    assert await cache_manager.get("REQ-1", "decomposernode", "v1.0.0", "setA") is None
