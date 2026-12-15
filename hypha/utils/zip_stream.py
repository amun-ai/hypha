"""Stream a ZIP from async member files without touching the event loop's default executor.

Why this exists (production incident, 2026-12-15): `stream_zip.async_stream_zip` drives the
synchronous zipper through `loop.run_in_executor(None, ...)` — the loop's DEFAULT thread pool — and
each `next()` blocks that thread in `run_coroutine_threadsafe(...).result()` (no timeout) until the
event loop delivers the next source chunk. With `NO_COMPRESSION_32` a single `next()` buffers a
WHOLE member file, so one zip download pins a default-pool thread for the length of a file.

The default pool is also where asyncio runs `getaddrinfo`. Fetching the next S3 chunk needs a new
connection, i.e. a DNS lookup, i.e. a default-pool thread. With 32 concurrent zip downloads (the
pool size is min(32, cpu+4)) every thread waited on a DNS lookup that could not get a thread: a
self-deadlock. Everything else that resolves a host queued behind it — new Postgres connections
(the artifact DB pool then reported "QueuePool limit ... reached"), S3 calls, workspace loads — so
the whole artifact API and every login that touched it hung, while /health stayed green.

This bridge is behaviourally identical to `async_stream_zip` except:
  * the zipper runs on a DEDICATED, bounded executor (`HYPHA_ZIP_STREAM_WORKERS`, default 16), so
    zip downloads can never starve the default pool. Extra concurrent downloads queue on their own
    executor instead of on DNS;
  * every handoff from the loop to the zipper thread has a timeout (`HYPHA_ZIP_CHUNK_TIMEOUT_S`,
    default 300), so a stalled source releases its thread instead of pinning it forever;
  * closing the stream (client disconnect) stops the zipper at its next handoff instead of letting
    it keep reading a whole file nobody will receive.
"""

import asyncio
import contextvars
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as _FutureTimeout
from typing import Any, AsyncIterable, AsyncIterator, Iterable, Optional

from stream_zip import stream_zip

logger = logging.getLogger("zip_stream")


def _env_number(name: str, default: float, cast=float):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = cast(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %s", name, raw, default)
        return default
    if not value > 0:
        logger.warning("%s=%r must be > 0; using %s", name, raw, default)
        return default
    return value


ZIP_STREAM_WORKERS = _env_number("HYPHA_ZIP_STREAM_WORKERS", 16, int)
ZIP_CHUNK_TIMEOUT_S = _env_number("HYPHA_ZIP_CHUNK_TIMEOUT_S", 300.0)

_executor: Optional[ThreadPoolExecutor] = None
_executor_lock = threading.Lock()


def get_zip_executor() -> ThreadPoolExecutor:
    """The process-wide executor reserved for zip streaming (created lazily)."""
    global _executor
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(
                    max_workers=ZIP_STREAM_WORKERS, thread_name_prefix="hypha-zip"
                )
    return _executor


class ZipSourceStalled(RuntimeError):
    """A member file (or the member list) produced nothing for `chunk_timeout` seconds."""


class _StreamClosed(RuntimeError):
    """The consumer went away; stop the zipper at the next handoff."""


async def isolated_async_stream_zip(
    files: AsyncIterable[Any],
    chunk_size: int = 65536,
    executor: Optional[ThreadPoolExecutor] = None,
    chunk_timeout: Optional[float] = None,
    **stream_zip_kwargs: Any,
) -> AsyncIterator[bytes]:
    """Drop-in replacement for `stream_zip.async_stream_zip` (same member-file tuples)."""
    loop = asyncio.get_running_loop()
    pool = executor or get_zip_executor()
    timeout = ZIP_CHUNK_TIMEOUT_S if chunk_timeout is None else chunk_timeout
    closed = threading.Event()
    done = object()

    def to_sync_iterable(async_iterable: AsyncIterable[Any]) -> Iterable[Any]:
        async_it = async_iterable.__aiter__()

        async def get_next():
            return await async_it.__anext__()

        while True:
            if closed.is_set():
                raise _StreamClosed("zip stream closed by consumer")
            fut = asyncio.run_coroutine_threadsafe(get_next(), loop)
            try:
                value = fut.result(timeout=timeout)
            except StopAsyncIteration:
                break
            except _FutureTimeout:
                fut.cancel()
                raise ZipSourceStalled(f"zip source produced nothing for {timeout}s")
            yield value

    sync_member_files = (
        member_file[0:4] + (to_sync_iterable(member_file[4]),)
        for member_file in to_sync_iterable(files)
    )
    zipped = iter(
        stream_zip(files=sync_member_files, chunk_size=chunk_size, **stream_zip_kwargs)
    )
    ctx = contextvars.copy_context()
    try:
        while True:
            chunk = await loop.run_in_executor(pool, ctx.run, next, zipped, done)
            if chunk is done:
                break
            yield chunk
    finally:
        # Client disconnect / cancellation: a zipper thread blocked in a handoff wakes at its
        # current fetch (or the timeout) and then stops instead of reading the rest of the file.
        closed.set()
