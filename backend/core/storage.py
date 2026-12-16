"""Shared state, so any API instance (or Lambda) sees the same data.

Two small interfaces, each with a local and an AWS implementation:

* BlobStore: whole documents (uploads, BM25 corpus, knowledge graph).
  Writes can be conditional on the version last read (S3 ETag / If-Match),
  which gives optimistic concurrency without a lock server.
* KVStore: small records (jobs, document registry, sessions, rate-limit
  counters). Local = one JSON file per key; AWS = one DynamoDB table.

STATE_BACKEND=local keeps everything under DATA_DIR, so several local API
processes sharing that directory (or Docker volume) share state too.
"""
import fcntl
import json
import os
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote

from backend.core.config import settings


class ConflictError(Exception):
    """A conditional write lost a race: re-read and retry."""


# --- Blob store ---------------------------------------------------------------

class BlobStore:
    def get(self, key: str) -> Optional[Tuple[bytes, str]]:
        """Returns (data, version) or None if missing."""
        raise NotImplementedError

    def version(self, key: str) -> Optional[str]:
        """Current version without downloading the body (None if missing)."""
        raise NotImplementedError

    def put(self, key: str, data: bytes, if_version: Optional[str] = "*any*") -> str:
        """Write and return the new version.

        if_version="*any*" -> unconditional; None -> only if the key does not
        exist; otherwise -> only if the current version equals if_version.
        Raises ConflictError when the condition fails.
        """
        raise NotImplementedError

    def delete(self, key: str) -> None:
        raise NotImplementedError


@contextmanager
def _file_lock(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # cross-process (and cross-container on a shared volume)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class LocalBlobStore(BlobStore):
    def __init__(self, root: str):
        self.root = root
        self._lock_path = os.path.join(root, ".lock")

    def _path(self, key: str) -> str:
        return os.path.join(self.root, *[quote(part, safe="") for part in key.split("/")])

    @staticmethod
    def _version_of(path: str) -> Optional[str]:
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return None
        return f"{st.st_mtime_ns}-{st.st_size}"

    def get(self, key):
        path = self._path(key)
        with _file_lock(self._lock_path):
            version = self._version_of(path)
            if version is None:
                return None
            with open(path, "rb") as f:
                return f.read(), version

    def version(self, key):
        return self._version_of(self._path(key))

    def put(self, key, data, if_version="*any*"):
        path = self._path(key)
        with _file_lock(self._lock_path):
            current = self._version_of(path)
            if if_version != "*any*" and current != if_version:
                raise ConflictError(key)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.tmp-{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)  # atomic: readers never see a half-written file
            # Guarantee a new version even within the same mtime tick.
            if self._version_of(path) == current:
                os.utime(path, ns=(time.time_ns(), (os.stat(path).st_mtime_ns + 1)))
            return self._version_of(path)

    def delete(self, key):
        with _file_lock(self._lock_path):
            try:
                os.remove(self._path(key))
            except FileNotFoundError:
                pass


class S3BlobStore(BlobStore):
    def __init__(self, bucket: str, prefix: str = "", client=None):
        import boto3

        self.bucket, self.prefix = bucket, prefix
        self.s3 = client or boto3.client("s3", region_name=settings.AWS_REGION)

    def _key(self, key):
        return f"{self.prefix}{key}"

    @staticmethod
    def _missing(exc) -> bool:
        return exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound")

    def get(self, key):
        from botocore.exceptions import ClientError

        try:
            obj = self.s3.get_object(Bucket=self.bucket, Key=self._key(key))
        except ClientError as exc:
            if self._missing(exc):
                return None
            raise
        return obj["Body"].read(), obj["ETag"]

    def version(self, key):
        from botocore.exceptions import ClientError

        try:
            return self.s3.head_object(Bucket=self.bucket, Key=self._key(key))["ETag"]
        except ClientError as exc:
            if self._missing(exc):
                return None
            raise

    def put(self, key, data, if_version="*any*"):
        from botocore.exceptions import ClientError

        kwargs = {}
        if if_version is None:
            kwargs["IfNoneMatch"] = "*"
        elif if_version != "*any*":
            kwargs["IfMatch"] = if_version
        try:
            return self.s3.put_object(Bucket=self.bucket, Key=self._key(key), Body=data, **kwargs)["ETag"]
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("PreconditionFailed", "ConditionalRequestConflict"):
                raise ConflictError(key) from exc
            raise

    def delete(self, key):
        self.s3.delete_object(Bucket=self.bucket, Key=self._key(key))


# --- Key-value store ----------------------------------------------------------

class KVStore:
    """Small JSON records keyed by strings like "job#<id>".

    Items with an `expires_at` epoch timestamp are treated as missing once expired.
    """

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def put(self, key: str, item: Dict[str, Any], if_absent: bool = False) -> bool:
        """Returns False (and writes nothing) if if_absent and the key exists."""
        raise NotImplementedError

    def update(self, key: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        """Shallow-merge fields into the item (creating it) and return the result."""
        raise NotImplementedError

    def delete(self, key: str) -> None:
        raise NotImplementedError

    def scan(self, prefix: str) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def incr(self, key: str, ttl_s: int) -> int:
        """Atomically add 1 to a counter and return the new value."""
        raise NotImplementedError


def _live(item):
    return item is not None and not (item.get("expires_at") and item["expires_at"] < time.time())


class LocalKVStore(KVStore):
    def __init__(self, root: str):
        self.root = root
        self._lock_path = os.path.join(root, ".lock")

    def _path(self, key):
        return os.path.join(self.root, quote(key, safe="") + ".json")

    def _read(self, key):
        try:
            with open(self._path(key)) as f:
                item = json.load(f)
        except FileNotFoundError:
            return None
        return item if _live(item) else None

    def _write(self, key, item):
        os.makedirs(self.root, exist_ok=True)
        tmp = f"{self._path(key)}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(item, f)
        os.replace(tmp, self._path(key))

    def get(self, key):
        return self._read(key)

    def put(self, key, item, if_absent=False):
        with _file_lock(self._lock_path):
            if if_absent and self._read(key) is not None:
                return False
            self._write(key, item)
            return True

    def update(self, key, fields):
        with _file_lock(self._lock_path):
            item = {**(self._read(key) or {}), **fields}
            self._write(key, item)
            return item

    def delete(self, key):
        with _file_lock(self._lock_path):
            try:
                os.remove(self._path(key))
            except FileNotFoundError:
                pass

    def scan(self, prefix):
        if not os.path.isdir(self.root):
            return []
        items = []
        for name in sorted(os.listdir(self.root)):
            if name.endswith(".json") and unquote(name[:-5]).startswith(prefix):
                item = self._read(unquote(name[:-5]))
                if item is not None:
                    items.append(item)
        return items

    def incr(self, key, ttl_s):
        with _file_lock(self._lock_path):
            item = self._read(key) or {"count": 0, "expires_at": time.time() + ttl_s}
            item["count"] += 1
            self._write(key, item)
            return item["count"]


class DynamoKVStore(KVStore):
    """Single-table design: partition key `pk`, JSON payload in `data`,
    DynamoDB TTL on `expires_at` (TTL deletion is lazy, so reads also filter)."""

    def __init__(self, table: str, client=None):
        import boto3

        self.table = table
        self.ddb = client or boto3.client("dynamodb", region_name=settings.AWS_REGION)

    def _to_item(self, key, item):
        out = {"pk": {"S": key}, "data": {"S": json.dumps(item)}}
        if item.get("expires_at"):
            out["expires_at"] = {"N": str(int(item["expires_at"]))}
        return out

    @staticmethod
    def _from_item(raw):
        if not raw:
            return None
        if "data" in raw:
            item = json.loads(raw["data"]["S"])
        else:  # counters are plain numeric attributes
            item = {"count": int(raw["count"]["N"])}
        return item if _live(item) else None

    def get(self, key):
        return self._from_item(self.ddb.get_item(TableName=self.table, Key={"pk": {"S": key}}, ConsistentRead=True).get("Item"))

    def put(self, key, item, if_absent=False):
        kwargs = {"ConditionExpression": "attribute_not_exists(pk)"} if if_absent else {}
        try:
            self.ddb.put_item(TableName=self.table, Item=self._to_item(key, item), **kwargs)
            return True
        except self.ddb.exceptions.ConditionalCheckFailedException:
            return False

    def update(self, key, fields):
        # Read-modify-write: fine because each record has a single writer
        # (the job's worker); counters use incr() which is atomic.
        item = {**(self.get(key) or {}), **fields}
        self.put(key, item)
        return item

    def delete(self, key):
        self.ddb.delete_item(TableName=self.table, Key={"pk": {"S": key}})

    def scan(self, prefix):
        items, kwargs = [], {}
        while True:
            page = self.ddb.scan(
                TableName=self.table,
                FilterExpression="begins_with(pk, :p)",
                ExpressionAttributeValues={":p": {"S": prefix}},
                **kwargs,
            )
            items += [i for i in (self._from_item(r) for r in page.get("Items", [])) if i is not None]
            if "LastEvaluatedKey" not in page:
                return items
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    def incr(self, key, ttl_s):
        resp = self.ddb.update_item(
            TableName=self.table,
            Key={"pk": {"S": key}},
            UpdateExpression="ADD #c :one SET expires_at = if_not_exists(expires_at, :exp)",
            ExpressionAttributeNames={"#c": "count"},
            ExpressionAttributeValues={":one": {"N": "1"}, ":exp": {"N": str(int(time.time() + ttl_s))}},
            ReturnValues="UPDATED_NEW",
        )
        return int(resp["Attributes"]["count"]["N"])


# --- Shared JSON document with a per-instance cache -----------------------------

class SharedJSON:
    """A JSON document in the BlobStore that every instance reads and updates.

    Reads are served from an in-memory cache (`build(raw)` turns the JSON into
    something query-ready, e.g. a BM25 index) and re-validated against the
    store's version at most every `refresh_s` seconds: that bounds how stale
    one instance can be after another instance writes.

    Updates are optimistic: read + version, apply the change, write only if
    the version is unchanged, otherwise retry. No lost updates when two
    workers ingest at the same time.
    """

    def __init__(self, key: str, empty, build, refresh_s: Optional[float] = None, store: Optional[BlobStore] = None):
        self.key, self._empty, self._build = key, empty, build
        self.refresh_s = settings.STATE_REFRESH_S if refresh_s is None else refresh_s
        self._store = store
        self._version: Optional[str] = "<unloaded>"
        self._value = None
        self._checked_at = 0.0

    @property
    def store(self) -> BlobStore:
        return self._store or get_blob_store()

    def read(self):
        now = time.monotonic()
        if self._version == "<unloaded>" or now - self._checked_at >= self.refresh_s:
            self._checked_at = now
            if self._version == "<unloaded>" or self.store.version(self.key) != self._version:
                self._load()
        return self._value

    def _fetch(self):
        got = self.store.get(self.key)
        return (json.loads(got[0]), got[1]) if got else (self._empty(), None)

    def _load(self):
        raw, self._version = self._fetch()
        self._value = self._build(raw)

    def update(self, mutate, max_attempts: int = 20):
        """`mutate(raw)` edits the JSON object in place. Returns the new built value."""
        for attempt in range(max_attempts):
            raw, version = self._fetch()
            mutate(raw)
            try:
                new_version = self.store.put(self.key, json.dumps(raw).encode(), if_version=version)
            except ConflictError:
                time.sleep(min(0.05 * 2 ** attempt, 1.0))
                continue
            self._value, self._version, self._checked_at = self._build(raw), new_version, time.monotonic()
            return self._value
        raise ConflictError(f"{self.key}: too many concurrent writers")


# --- Factories ----------------------------------------------------------------

_blob_store: Optional[BlobStore] = None
_kv_store: Optional[KVStore] = None


def get_blob_store() -> BlobStore:
    global _blob_store
    if _blob_store is None:
        if settings.STATE_BACKEND == "aws":
            _blob_store = S3BlobStore(settings.S3_BUCKET)
        else:
            _blob_store = LocalBlobStore(os.path.join(settings.DATA_DIR, "blobs"))
    return _blob_store


def get_kv_store() -> KVStore:
    global _kv_store
    if _kv_store is None:
        if settings.STATE_BACKEND == "aws":
            _kv_store = DynamoKVStore(settings.DYNAMODB_TABLE)
        else:
            _kv_store = LocalKVStore(os.path.join(settings.DATA_DIR, "kv"))
    return _kv_store


def reset_stores() -> None:
    """Forget cached clients (tests; simulating a fresh instance)."""
    global _blob_store, _kv_store
    _blob_store = _kv_store = None
