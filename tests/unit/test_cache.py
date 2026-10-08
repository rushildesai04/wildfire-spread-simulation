"""Raw cache: reuse, corruption recovery, path safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from wildfire.core.paths import DataPaths
from wildfire.core.provenance import SourceArtifact
from wildfire.data.cache import RawCache, bbox_tag, safe_component


def test_second_fetch_is_a_cache_hit(data_paths: DataPaths) -> None:
    cache = RawCache(data_paths)
    path = cache.path_for("prov", "ds", "item1", "file.csv")
    calls = []

    def write(tmp: Path) -> None:
        calls.append(tmp)
        tmp.write_text("a,b\n1,2\n")

    a1 = cache.get_or_fetch(path, write, SourceArtifact(identifier="item1", url="https://x/y"))
    a2 = cache.get_or_fetch(path, write, SourceArtifact(identifier="item1", url="https://x/y"))
    assert len(calls) == 1
    assert a1 == a2
    assert a1.sha256 and a1.retrieved_at and a1.local_path == "raw/prov/ds/item1/file.csv"
    assert path.with_name("file.csv.provenance.json").exists()


def test_corrupted_entry_is_refetched(data_paths: DataPaths) -> None:
    cache = RawCache(data_paths)
    path = cache.path_for("prov", "ds", "item1", "f.txt")
    n = 0

    def write(tmp: Path) -> None:
        nonlocal n
        n += 1
        tmp.write_text("payload")

    cache.get_or_fetch(path, write, SourceArtifact(identifier="i"))
    path.write_text("truncated")
    cache.get_or_fetch(path, write, SourceArtifact(identifier="i"))
    assert n == 2 and path.read_text() == "payload"


def test_failed_write_leaves_no_entry(data_paths: DataPaths) -> None:
    cache = RawCache(data_paths)
    path = cache.path_for("prov", "ds", "item1", "f.txt")

    def boom(tmp: Path) -> None:
        tmp.write_text("partial")
        raise RuntimeError("network died")

    with pytest.raises(RuntimeError, match="network died"):
        cache.get_or_fetch(path, boom, SourceArtifact(identifier="i"))
    assert cache.lookup(path) is None
    assert not path.exists()
    assert list(path.parent.iterdir()) == []  # temp file cleaned up


def test_untrusted_identifiers_cannot_escape_cache(data_paths: DataPaths) -> None:
    cache = RawCache(data_paths)
    p = cache.path_for("prov", "../../etc", "a/b", "..")
    assert p.resolve().is_relative_to(data_paths.raw.resolve())
    assert safe_component("S2A_T10SGH_20210827T185458_L2A") == "S2A_T10SGH_20210827T185458_L2A"
    assert "/" not in safe_component("a/b") and ".." not in safe_component("..")


def test_bbox_tag_is_deterministic() -> None:
    assert bbox_tag((-120.2, 38.7, -120.1, 38.8)) == "w-120.2000_s38.7000_e-120.1000_n38.8000"
