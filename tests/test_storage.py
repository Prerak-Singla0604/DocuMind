"""BlobStore / KVStore / SharedJSON on both backends: local files and AWS (moto)."""
import threading
import time

import pytest

from backend.core import storage
from backend.core.storage import ConflictError, SharedJSON


@pytest.fixture(params=["local", "aws"])
def backend(request, fakes):
    if request.param == "aws":
        request.getfixturevalue("aws_state")
    return request.param


def test_blob_roundtrip_and_versions(backend):
    blobs = storage.get_blob_store()
    assert blobs.get("a/b.json") is None and blobs.version("a/b.json") is None

    v1 = blobs.put("a/b.json", b"one")
    assert blobs.get("a/b.json") == (b"one", v1)
    assert blobs.version("a/b.json") == v1

    v2 = blobs.put("a/b.json", b"two", if_version=v1)
    assert v2 != v1
    blobs.delete("a/b.json")
    assert blobs.get("a/b.json") is None


def test_blob_conditional_writes_detect_conflicts(backend):
    blobs = storage.get_blob_store()
    v1 = blobs.put("k", b"one", if_version=None)  # create-only

    with pytest.raises(ConflictError):
        blobs.put("k", b"again", if_version=None)
    blobs.put("k", b"two", if_version=v1)
    with pytest.raises(ConflictError):
        blobs.put("k", b"stale", if_version=v1)  # someone else wrote since v1
    assert blobs.get("k")[0] == b"two"


def test_kv_operations(backend):
    kv = storage.get_kv_store()
    assert kv.put("job#1", {"status": "queued"}) is True
    assert kv.put("job#1", {"status": "other"}, if_absent=True) is False
    assert kv.update("job#1", {"status": "done", "n": 3}) == {"status": "done", "n": 3}
    kv.put("job#2", {"status": "queued"})
    kv.put("doc#x", {"status": "indexed"})

    assert sorted(i["status"] for i in kv.scan("job#")) == ["done", "queued"]
    kv.delete("job#2")
    assert kv.get("job#2") is None
    assert [kv.incr("ctr", ttl_s=60) for _ in range(3)] == [1, 2, 3]


def test_kv_expired_items_are_invisible(backend):
    kv = storage.get_kv_store()
    kv.put("session#old", {"turns": [], "expires_at": time.time() - 1})

    assert kv.get("session#old") is None
    assert kv.scan("session#") == []


def test_shared_json_has_no_lost_updates_under_concurrency(backend):
    # Eight "instances" (separate SharedJSON caches) appending at once.
    docs = [SharedJSON("counter.json", empty=lambda: {"items": []}, build=lambda raw: raw, refresh_s=0) for _ in range(8)]

    def worker(doc, n):
        for i in range(5):
            doc.update(lambda raw: raw["items"].append(f"{n}-{i}"))

    threads = [threading.Thread(target=worker, args=(d, n)) for n, d in enumerate(docs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(docs[0].read()["items"]) == 40


def test_shared_json_cache_refreshes_after_another_instance_writes(backend):
    builds = []
    reader = SharedJSON("doc.json", empty=lambda: {"v": 0}, build=lambda raw: builds.append(raw) or raw, refresh_s=0)
    writer = SharedJSON("doc.json", empty=lambda: {"v": 0}, build=lambda raw: raw, refresh_s=0)

    assert reader.read() == {"v": 0}
    reader.read()
    assert len(builds) == 1  # unchanged version: served from cache, no rebuild

    writer.update(lambda raw: raw.update(v=1))
    assert reader.read() == {"v": 1}


def test_shared_json_staleness_is_bounded_by_refresh_interval(backend):
    reader = SharedJSON("doc.json", empty=lambda: {"v": 0}, build=lambda raw: raw, refresh_s=3600)
    writer = SharedJSON("doc.json", empty=lambda: {"v": 0}, build=lambda raw: raw, refresh_s=0)
    reader.read()

    writer.update(lambda raw: raw.update(v=1))

    assert reader.read() == {"v": 0}  # within refresh_s: cached value
    reader._checked_at -= 3600
    assert reader.read() == {"v": 1}
