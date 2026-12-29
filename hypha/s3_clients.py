"""One open S3 client for each S3 configuration, used by many requests.

Making an aiobotocore client is expensive: it reads the service description and builds the
client class again, which takes 120 to 210 ms of CPU on the event loop. A server
that makes a new client for each file it sends spends nearly all of its time on that.
"""

import asyncio
import logging
import os
import sys
from collections import OrderedDict

from aiobotocore.session import get_session
from botocore.config import Config

LOGLEVEL = os.environ.get("HYPHA_LOGLEVEL", "WARNING").upper()
logging.basicConfig(level=LOGLEVEL, stream=sys.stdout)
logger = logging.getLogger("s3-clients")
logger.setLevel(LOGLEVEL)


def new_client(endpoint_url, access_key_id, secret_access_key, region_name):
    """Make a client that belongs to the caller alone. Use it with ``async with``."""
    # Proxies are off by default: HTTP_PROXY variables can cause put_object to hang with
    # some S3/MinIO configurations.
    disable_proxy = os.environ.get("HYPHA_S3_DISABLE_PROXY", "true").lower() != "false"
    return get_session().create_client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        region_name=region_name,
        config=Config(
            connect_timeout=60,
            read_timeout=300,
            proxies={"http": None, "https": None} if disable_proxy else None,
            # 0 is "no limit". The default of 10 connections would make the eleventh
            # download at the same time wait, now that many of them share a client.
            max_pool_connections=0,
        ),
    )


class _Entry:
    """A client, and how many requests use it now."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.context = None
        self.client = None
        self.users = 0


class _Borrowed:
    """A shared client in the hands of one user.

    A file that is opened and not read to its end keeps its connection busy. Closing the
    client used to end that; now ``close`` ends it for what this user has opened.
    """

    def __init__(self, client):
        self._client = client
        self._bodies = []

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def get_object(self, **kwargs):
        response = await self._client.get_object(**kwargs)
        self._bodies = [body for body in self._bodies if not body.closed]
        self._bodies.append(response["Body"])
        return response

    def close(self):
        for body in self._bodies:
            body.close()  # does nothing to one that was read to its end


class _Lease:
    """What ``S3Clients.get`` returns: ``async with`` gives the client and does not close it."""

    def __init__(self, clients, config):
        self._clients = clients
        self._config = config
        self._entry = None
        self._borrowed = None
        self._own = None

    async def __aenter__(self):
        self._entry = await self._clients._take(self._config)
        if self._entry is not None:
            self._borrowed = _Borrowed(self._entry.client)
            return self._borrowed
        self._own = new_client(*self._config)
        return await self._own.__aenter__()

    async def __aexit__(self, *args):
        if self._own is not None:
            return await self._own.__aexit__(*args)
        self._entry.users -= 1
        self._borrowed.close()


class S3Clients:
    """The open clients of a server.

    ``get`` can be called at any time. Before ``start``, after ``stop``, and on another event
    loop than the one of ``start``, each use gets a client of its own, which is closed after it.
    """

    def __init__(self, max_clients=16):
        # Artifacts can bring their own S3 credentials, so the number must have a limit.
        self._max_clients = max_clients
        self._entries = OrderedDict()  # the one used longest ago is the first
        self._loop = None
        self._closing = set()

    def start(self):
        """Share clients from now on, on the running event loop."""
        self._loop = asyncio.get_running_loop()

    async def stop(self):
        """Close all clients."""
        self._loop = None
        while self._entries:
            await self._close(self._entries.popitem()[1])
        if self._closing:
            await asyncio.wait(self._closing)

    def get(self, endpoint_url, access_key_id, secret_access_key, region_name):
        """Get a client, to be used with ``async with``."""
        return _Lease(
            self, (endpoint_url, access_key_id, secret_access_key, region_name)
        )

    async def _take(self, config):
        """Return an entry with an open client, or None if this use needs its own client."""
        if self._loop is not asyncio.get_running_loop():
            return None
        entry, unused = self._entries.get(config), None
        if entry is None:
            if len(self._entries) >= self._max_clients:
                key = next((k for k, e in self._entries.items() if not e.users), None)
                if key is None:
                    return None
                unused = self._entries.pop(key)
            entry = self._entries[config] = _Entry()
        self._entries.move_to_end(config)
        entry.users += 1
        try:
            if unused is not None:
                await self._close(unused)
            async with entry.lock:
                if entry.client is None:
                    context = new_client(*config)
                    entry.client = await context.__aenter__()
                    entry.context = context
        except BaseException:
            entry.users -= 1
            if entry.client is None and not entry.users:
                if self._entries.get(config) is entry:
                    del self._entries[config]
            raise
        return entry

    async def _close(self, entry):
        # In a task of its own: a request that is cancelled must not leave a client half closed.
        task = asyncio.ensure_future(self._close_now(entry))
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
        await asyncio.shield(task)

    @staticmethod
    async def _close_now(entry):
        async with entry.lock:  # it may still be opening
            if entry.context is None:
                return
            try:
                await entry.context.__aexit__(None, None, None)
            except Exception as err:
                logger.warning("Failed to close an S3 client: %s", err)
