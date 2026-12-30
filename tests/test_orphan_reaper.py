"""Startup-safe orphan-service reaping (#0015).

Regression coverage for the 2026-07-29 hypha-server CrashLoop outage.

Root cause: a server crash leaves thousands of dead WebSocket clients' service
registrations in Redis. Startup used to reap them SYNCHRONOUSLY in the
readiness path (``init()`` awaited ``_cleanup_orphaned_client_services``), which
pinged every orphan SEQUENTIALLY with a 3s timeout. A dead client never
answers, so a ~1700-orphan pile cost ~1700 x 3s ~= 85 min of boot time —
blowing past the 15-min startup probe and CrashLooping the pod, which only made
the pile grow on the next boot.

The fix has two parts, both asserted here (docker-free, fakeredis):
  1. The reap is moved OUT of the readiness path into a post-startup background
     task, so a large pre-existing pile never delays ``init()``.
  2. The reap pings orphans CONCURRENTLY (concurrency-capped), so even one pass
     over a large pile is bounded, not O(N x timeout).
  3. A CONTINUOUS background reaper keeps the pile trimmed so it never grows to
     a restart-choking size.
"""
import asyncio
import time

import pytest
import pytest_asyncio

from hypha.core.store import RedisStore

pytestmark = pytest.mark.asyncio


async def _seed_orphan(redis, workspace, client_id, extra=True):
    """Seed a dead client's service keys in Redis (values are never parsed by
    the reap — it scans + deletes by key pattern only)."""
    keys = [f"services:public|built-in:{workspace}/{client_id}:built-in@default"]
    if extra:
        keys.append(
            f"services:public|test:{workspace}/{client_id}:my-service@default"
        )
    for k in keys:
        await redis.set(k, b"{}")
    return keys


async def _orphan_keys(store, workspace, client_id):
    return await store._scan_keys(
        f"services:*|*:{workspace}/{client_id}:*@*"
    )


async def test_reap_removes_dead_clients_concurrently(monkeypatch):
    """A direct reap removes every dead client's service keys, and runs the
    pings CONCURRENTLY so a pile of orphans is bounded, not O(N x timeout)."""
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_PING_TIMEOUT", "1")
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_CONCURRENCY", "50")
    store = RedisStore(None, redis_uri=None)
    await store.init(reset_redis=True)
    try:
        n = 8
        for i in range(n):
            await _seed_orphan(store._redis, "ws-dead", f"deadclient{i}")
        # Sanity: seeded keys exist (2 per client).
        for i in range(n):
            assert await _orphan_keys(store, "ws-dead", f"deadclient{i}")

        t0 = time.perf_counter()
        await store._cleanup_orphaned_client_services()
        elapsed = time.perf_counter() - t0
        # Removed only when the ping is missed twice in a row.
        await store._cleanup_orphaned_client_services()

        # All dead clients' keys (built-in AND the extra service) are gone.
        for i in range(n):
            assert not await _orphan_keys(store, "ws-dead", f"deadclient{i}"), (
                f"deadclient{i} keys should have been reaped"
            )

        # Concurrency proof: sequential would be ~n x 1s = ~8s; concurrent is
        # ~1s. Generous bound to stay non-flaky while still failing the old
        # sequential implementation.
        assert elapsed < 5, (
            f"reap took {elapsed:.1f}s for {n} orphans — expected concurrent "
            f"(~1s), got sequential-like timing"
        )
    finally:
        await store.teardown()


async def test_reap_is_not_in_readiness_path(monkeypatch):
    """A pre-existing orphan pile must NOT delay init(): the reap is deferred to
    a background task. Right after init() returns, the orphans are still present
    (init did not reap them inline) and the background reaper task exists."""
    # Keep the background reaper parked so this test observes the post-init
    # state deterministically (no race with the first background pass).
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INITIAL_DELAY", "60")
    store = RedisStore(None, redis_uri=None)

    # Seed the pile BEFORE init (reset_redis=False → no flush).
    n = 10
    for i in range(n):
        await _seed_orphan(store._redis, "ws-crash", f"orphan{i}")

    t0 = time.perf_counter()
    await store.init(reset_redis=False)
    elapsed = time.perf_counter() - t0
    try:
        # Core reproduction: init did NOT block on the pile. With the old
        # sequential in-readiness reap this would be ~n x 3s = ~30s; deferred it
        # is a normal init.
        assert elapsed < 20, f"init() took {elapsed:.1f}s — reap not deferred?"

        # init did NOT reap inline — orphans survive because the background
        # reaper is still parked (60s initial delay).
        for i in range(n):
            assert await _orphan_keys(store, "ws-crash", f"orphan{i}"), (
                f"orphan{i} was reaped inline — reap is still in the readiness path"
            )

        # The deferred reaper task exists.
        assert store._orphan_reaper_task is not None
    finally:
        await store.teardown()


async def test_background_reaper_removes_pile(monkeypatch):
    """The post-startup background reaper eventually clears an orphan pile
    without any manual invocation."""
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INITIAL_DELAY", "0.2")
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INTERVAL", "0.5")
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_PING_TIMEOUT", "1")
    store = RedisStore(None, redis_uri=None)

    n = 5
    for i in range(n):
        await _seed_orphan(store._redis, "ws-bg", f"bgorphan{i}")
    await store.init(reset_redis=False)
    try:
        # Poll for the background reaper to clear the pile.
        deadline = time.perf_counter() + 15
        cleared = False
        while time.perf_counter() < deadline:
            remaining = 0
            for i in range(n):
                if await _orphan_keys(store, "ws-bg", f"bgorphan{i}"):
                    remaining += 1
            if remaining == 0:
                cleared = True
                break
            await asyncio.sleep(0.5)
        assert cleared, "background reaper did not clear the orphan pile in time"
    finally:
        await store.teardown()


async def test_reaper_task_started_and_cancelled(monkeypatch):
    """The reaper task is created on init and finished (cancelled) on teardown,
    mirroring the malloc_trim task lifecycle."""
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INITIAL_DELAY", "60")
    store = RedisStore(None, redis_uri=None)
    await store.init(reset_redis=True)
    try:
        assert store._orphan_reaper_task is not None
    finally:
        await store.teardown()
    assert store._orphan_reaper_task.done()


class _PingRpc:
    """Stands in for the checker's RPC: clients in ``silent`` do not answer."""

    def __init__(self, silent):
        self.silent = silent

    async def get_remote_service(self, service_id, options=None):
        client = service_id.split(":")[0]
        if client in self.silent:
            raise TimeoutError(client)

        class _Service:
            async def ping(self, _):
                return "pong"

        return _Service()

    async def disconnect(self):
        pass


@pytest_asyncio.fixture
async def pinged_store(monkeypatch):
    """A store whose orphan pings are answered by all clients that are not in
    ``store.silent``; the background reaper is parked."""
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INITIAL_DELAY", "60")
    store = RedisStore(None, redis_uri=None)
    await store.init(reset_redis=True)
    store.silent = set()
    create_rpc = store.create_rpc

    def _create_rpc(*args, **kwargs):
        if kwargs.get("client_id") == "orphan-checker":
            return _PingRpc(store.silent)
        return create_rpc(*args, **kwargs)

    monkeypatch.setattr(store, "create_rpc", _create_rpc)
    yield store
    await store.teardown()


async def test_live_clients_survive_one_missed_ping(pinged_store):
    """A server that is busy for a moment gets no answer in time from clients
    that are alive. They keep their services."""
    store = pinged_store
    clients = [f"live{i}" for i in range(5)]
    for c in clients:
        await _seed_orphan(store._redis, "ws-live", c)

    store.silent.update(f"ws-live/{c}" for c in clients)
    await store._cleanup_orphaned_client_services()
    for c in clients:
        assert len(await _orphan_keys(store, "ws-live", c)) == 2

    # They answer again, so the miss is forgotten ...
    store.silent.clear()
    await store._cleanup_orphaned_client_services()
    # ... and a later single miss does not count as the second one.
    store.silent.update(f"ws-live/{c}" for c in clients)
    await store._cleanup_orphaned_client_services()
    for c in clients:
        assert len(await _orphan_keys(store, "ws-live", c)) == 2


async def test_only_the_client_that_missed_twice_is_removed(pinged_store):
    store = pinged_store
    for c in ("dead", "slow-once", "live", "died-later"):
        await _seed_orphan(store._redis, "ws-mix", c)

    store.silent.update({"ws-mix/dead", "ws-mix/slow-once"})
    await store._cleanup_orphaned_client_services()
    store.silent.clear()
    store.silent.update({"ws-mix/dead", "ws-mix/died-later"})
    await store._cleanup_orphaned_client_services()

    assert not await _orphan_keys(store, "ws-mix", "dead")
    for c in ("slow-once", "live", "died-later"):
        assert len(await _orphan_keys(store, "ws-mix", c)) == 2, c

    await store._cleanup_orphaned_client_services()
    assert not await _orphan_keys(store, "ws-mix", "died-later")


async def test_a_client_that_comes_back_starts_afresh(pinged_store):
    """After its services were removed, a client that registers again under the
    same id needs two missed pings again."""
    store = pinged_store
    store.silent.add("ws-back/c")
    await _seed_orphan(store._redis, "ws-back", "c")
    await store._cleanup_orphaned_client_services()
    await store._cleanup_orphaned_client_services()
    assert not await _orphan_keys(store, "ws-back", "c")

    await _seed_orphan(store._redis, "ws-back", "c")
    await store._cleanup_orphaned_client_services()
    assert len(await _orphan_keys(store, "ws-back", "c")) == 2


async def test_a_miss_is_forgotten_when_no_client_is_left(pinged_store):
    """The client that missed a ping left properly, and no other is there."""
    store = pinged_store
    store.silent.add("ws-gone/c")
    keys = await _seed_orphan(store._redis, "ws-gone", "c")
    await store._cleanup_orphaned_client_services()
    assert store._orphan_suspects
    await store._redis.delete(*keys)
    await store._cleanup_orphaned_client_services()

    await _seed_orphan(store._redis, "ws-gone", "c")
    await store._cleanup_orphaned_client_services()
    assert len(await _orphan_keys(store, "ws-gone", "c")) == 2


async def test_misses_do_not_count_across_a_time_without_leadership(
    pinged_store, monkeypatch
):
    store = pinged_store
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INITIAL_DELAY", "0")
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INTERVAL", "0.05")
    store._orphan_suspects = {"kept from the time as leader"}
    monkeypatch.setattr(store, "is_leader", lambda: False)
    loop = asyncio.create_task(store._orphan_reaper_loop())
    await asyncio.sleep(0.2)
    loop.cancel()
    await loop
    assert store._orphan_suspects == set()


async def test_dead_clients_are_cleared_when_the_loop_is_off(pinged_store, monkeypatch):
    """HYPHA_ORPHAN_REAP_INTERVAL=0: the pass after boot is confirmed by one more
    pass, then the task ends."""
    import hypha.core.store as store_module

    store = pinged_store
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INITIAL_DELAY", "0")
    monkeypatch.setenv("HYPHA_ORPHAN_REAP_INTERVAL", "0")
    monkeypatch.setattr(store_module, "ORPHAN_CONFIRM_DELAY", 0.05)
    await _seed_orphan(store._redis, "ws-off", "dead")
    await _seed_orphan(store._redis, "ws-off", "live")
    store.silent.add("ws-off/dead")
    await asyncio.wait_for(store._orphan_reaper_loop(), timeout=10)
    assert not await _orphan_keys(store, "ws-off", "dead")
    assert len(await _orphan_keys(store, "ws-off", "live")) == 2
