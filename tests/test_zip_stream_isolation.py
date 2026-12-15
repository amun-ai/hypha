"""Zip streaming must not deadlock the event loop's default executor (incident 2026-12-15).

`stream_zip.async_stream_zip` runs the zipper on the DEFAULT thread pool and blocks each thread
until the loop delivers the next source chunk. Fetching a chunk from S3 needs a DNS lookup, which
asyncio ALSO runs on the default pool. Once concurrent zip downloads fill that pool, every thread
waits on a lookup that can never get a thread. Production deadlocked at 32/32 threads with 1045
queued jobs, which exhausted the artifact DB pool and hung the artifact API.

The tests shrink the default pool to ONE thread and make every source chunk do what a cold S3 read
does: hop through the default pool. That reproduces the deadlock with the library deterministically
and in milliseconds, without S3 or DNS.
"""

import asyncio
import io
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from stat import S_IFREG

import pytest
from stream_zip import NO_COMPRESSION_32, async_stream_zip

from hypha.utils.zip_stream import ZipSourceStalled, isolated_async_stream_zip

FILES = {"a.txt": [b"alpha-" * 50, b"tail-a"], "dir/b.bin": [bytes(range(256)) * 4]}
MODIFIED = datetime(2026, 12, 15, 13, 8, 0)


def _members(needs_default_pool: bool):
    async def chunks(parts):
        loop = asyncio.get_running_loop()
        for part in parts:
            if needs_default_pool:
                # What getaddrinfo does for a fresh S3 connection: a default-pool job.
                part = await loop.run_in_executor(None, lambda p=part: p)
            yield part

    async def members():
        for name, parts in FILES.items():
            yield (name, MODIFIED, S_IFREG | 0o600, NO_COMPRESSION_32, chunks(parts))

    return members()


async def _collect(agen):
    return b"".join([c async for c in agen])


def _run_with_default_pool(size, coro_factory, timeout):
    loop = asyncio.new_event_loop()
    pool = ThreadPoolExecutor(max_workers=size)
    loop.set_default_executor(pool)
    asyncio.set_event_loop(loop)

    async def body():
        return await asyncio.wait_for(coro_factory(), timeout)

    async def cancel_pending():
        # A deadlocked zipper thread is blocked on a run_coroutine_threadsafe future. Cancelling
        # every pending task cancels that future, so the thread unwinds instead of keeping the
        # test process alive forever.
        me = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks() if t is not me]
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    try:
        return loop.run_until_complete(body())
    finally:
        loop.run_until_complete(cancel_pending())
        pool.shutdown(wait=False, cancel_futures=True)
        asyncio.set_event_loop(None)
        loop.close()


def _assert_valid_zip(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert sorted(z.namelist()) == sorted(FILES)
        for name, parts in FILES.items():
            assert z.read(name) == b"".join(parts)


def test_library_deadlocks_when_default_pool_is_full():
    """The mechanism, pinned: with the library, a saturated default pool never finishes."""
    with pytest.raises(asyncio.TimeoutError):
        _run_with_default_pool(1, lambda: _collect(async_stream_zip(_members(True))), timeout=2)


def test_isolated_stream_completes_when_default_pool_is_full():
    data = _run_with_default_pool(
        1, lambda: _collect(isolated_async_stream_zip(_members(True))), timeout=10
    )
    _assert_valid_zip(data)


def test_isolated_output_is_byte_identical_to_library():
    lib = asyncio.run(_collect(async_stream_zip(_members(False))))
    iso = asyncio.run(_collect(isolated_async_stream_zip(_members(False))))
    assert iso == lib
    _assert_valid_zip(iso)


def test_stalled_source_releases_its_thread():
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zip-test")

    async def stalled_chunks():
        await asyncio.Event().wait()   # never set: an S3 read that never answers
        yield b"never"

    async def members():
        yield ("x", MODIFIED, S_IFREG | 0o600, NO_COMPRESSION_32, stalled_chunks())

    async def main():
        start = time.monotonic()
        with pytest.raises(ZipSourceStalled):
            await _collect(isolated_async_stream_zip(members(), executor=pool, chunk_timeout=0.5))
        assert time.monotonic() - start < 5
        # The single zip thread is free again: a stall must not pin it forever.
        assert await asyncio.get_running_loop().run_in_executor(pool, lambda: "free") == "free"

    asyncio.run(main())


def test_consumer_close_stops_reading_the_source():
    pulled = []
    many = 200

    async def chunks():
        for i in range(many):
            pulled.append(i)
            await asyncio.sleep(0.005)
            yield b"y" * 1024

    async def members():
        yield ("big", MODIFIED, S_IFREG | 0o600, NO_COMPRESSION_32, chunks())

    pool = ThreadPoolExecutor(max_workers=1)

    async def main():
        agen = isolated_async_stream_zip(members(), executor=pool, chunk_size=1024)
        task = asyncio.ensure_future(agen.__anext__())
        await asyncio.sleep(0.1)       # zipper is mid-file (NO_COMPRESSION_32 buffers a file)
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, StopAsyncIteration):
            pass
        await agen.aclose()            # the client went away
        await asyncio.get_running_loop().run_in_executor(pool, lambda: None)  # thread drained
        return len(pulled)

    n = asyncio.run(main())
    assert n < many, f"zipper kept reading after the consumer closed ({n}/{many} chunks)"
