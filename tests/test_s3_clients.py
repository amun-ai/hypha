"""S3 clients are shared between requests. No S3 service is needed: a small web server stands in."""
import asyncio

import aiohttp.web
import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route

from hypha import s3_clients
from hypha.s3 import FSFileResponse
from hypha.s3_clients import S3Clients

BODY = b"x" * 300_000


class Store:
    """Answers each GET with BODY; counts connections, and can hold the answers back."""

    def __init__(self):
        self.connections = set()
        self.open = set()
        self.now = self.most = 0
        self.hold = None

    async def answer(self, request):
        self.connections.add(id(request.transport))
        self.now += 1
        self.most = max(self.most, self.now)
        try:
            if self.hold:
                await self.hold.wait()
            response = aiohttp.web.StreamResponse(headers={"ETag": '"x"', "Last-Modified": "Fri, 25 Dec 2020 00:00:00 GMT"})
            response.content_length = len(BODY) * (100 if request.path.endswith("large") else 1)
            await response.prepare(request)
            for _ in range(response.content_length // len(BODY)):
                await response.write(BODY)
            return response
        finally:
            self.now -= 1

    async def __aenter__(self):
        app = aiohttp.web.Application()
        app.router.add_get("/{path:.*}", self.answer)
        self.runner = aiohttp.web.AppRunner(app, shutdown_timeout=0.5)
        await self.runner.setup()
        site = aiohttp.web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = "http://127.0.0.1:%d" % site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *args):
        if self.hold:
            self.hold.set()
        await self.runner.cleanup()


@pytest.fixture
def made(monkeypatch):
    """The clients that were made, and how many of them were closed."""

    class Made(list):
        closed = 0
        delay = 0

    made, new = Made(), s3_clients.new_client

    class Counted:
        def __init__(self, context):
            self.context = context

        async def __aenter__(self):
            await asyncio.sleep(made.delay)
            return await self.context.__aenter__()

        async def __aexit__(self, *args):
            await asyncio.sleep(made.delay)
            result = await self.context.__aexit__(*args)
            made.closed += 1
            return result

    def count(*config):
        made.append(config)
        return Counted(new(*config))

    monkeypatch.setattr(s3_clients, "new_client", count)
    return made


def config(url, key="key"):
    return url, key, "secret", "us-east-1"


async def read(clients, url, key="key", name="file"):
    async with clients.get(*config(url, key)) as client:
        response = await client.get_object(Bucket="bucket", Key=name)
        return await response["Body"].read()


def test_one_client_for_all_that_use_the_same_configuration(made):
    async def go():
        async with Store() as store:
            clients = S3Clients()
            clients.start()
            assert await asyncio.gather(*(read(clients, store.url) for _ in range(30))) == [BODY] * 30
            assert len(made) == 1 and made.closed == 0
            assert await read(clients, store.url, key="another") == BODY
            assert [c[1] for c in made] == ["key", "another"]
            await clients.stop()
            assert made.closed == 2

    asyncio.run(go())


def test_many_downloads_at_the_same_time_do_not_wait_for_each_other():
    async def go():
        async with Store() as store:
            store.hold = asyncio.Event()
            clients = S3Clients()
            clients.start()
            tasks = [asyncio.create_task(read(clients, store.url)) for _ in range(40)]
            for _ in range(500):
                if store.now == 40:
                    break
                await asyncio.sleep(0.01)
            assert store.most == 40
            store.hold.set()
            assert await asyncio.gather(*tasks) == [BODY] * 40
            await clients.stop()

    asyncio.run(go())


@pytest.mark.parametrize("state", ["not started", "stopped", "another loop"])
def test_a_client_of_its_own_when_none_can_be_shared(made, state):
    clients = S3Clients()

    async def start():
        clients.start()

    async def go():
        if state == "stopped":
            clients.start()
            await clients.stop()
        async with Store() as store:
            for n in (1, 2):
                assert await read(clients, store.url) == BODY
                assert len(made) == made.closed == n

    if state == "another loop":
        asyncio.run(start())
    asyncio.run(go())


def test_the_number_of_open_clients_has_a_limit(made):
    async def go():
        async with Store() as store:
            clients = S3Clients(max_clients=2)
            clients.start()
            for key in "abac":  # c takes the place of b, which was used longest ago
                await read(clients, store.url, key)
            assert [c[1] for c in made] == ["a", "b", "c"] and made.closed == 1
            await read(clients, store.url, "a")
            assert len(made) == 3
            async with clients.get(*config(store.url, "a")), clients.get(*config(store.url, "c")):
                await read(clients, store.url, "d")  # both are in use: d is not kept
                assert len(made) == 4 and made.closed == 2
                await read(clients, store.url, "a")
                assert len(made) == 4
            await clients.stop()
            assert made.closed == 4

    asyncio.run(go())


def test_no_client_stays_open_when_the_server_stops_or_a_request_is_cancelled(made):
    async def go():
        made.delay = 0.1
        async with Store() as store:
            clients = S3Clients(max_clients=1)
            clients.start()
            await read(clients, store.url, "a")
            task = asyncio.create_task(read(clients, store.url, "b"))  # closes the client of a
            await asyncio.sleep(0.05)
            task.cancel()
            assert await asyncio.gather(task, return_exceptions=True) and made.closed == 0
            task = asyncio.create_task(read(clients, store.url, "c"))
            await asyncio.sleep(0.05)  # it is still opening
            await clients.stop()
            await asyncio.gather(task, return_exceptions=True)
            assert [c[1] for c in made] == ["a", "c"] and made.closed == 2

    asyncio.run(go())


def test_a_client_that_cannot_be_made_is_tried_again(made, monkeypatch):
    async def go():
        async with Store() as store:
            clients = S3Clients()
            clients.start()
            count = s3_clients.new_client

            def fail(*args):
                raise RuntimeError("no")

            monkeypatch.setattr(s3_clients, "new_client", fail)
            results = await asyncio.gather(*(read(clients, store.url) for _ in range(3)), return_exceptions=True)
            assert [str(e) for e in results] == ["no"] * 3
            assert not clients._entries
            monkeypatch.setattr(s3_clients, "new_client", count)
            assert await read(clients, store.url) == BODY
            await clients.stop()

    asyncio.run(go())


def test_connections_are_used_again():
    async def go():
        async with Store() as store:
            clients = S3Clients()
            clients.start()
            for _ in range(10):
                assert await read(clients, store.url) == BODY
            assert len(store.connections) == 1
            await clients.stop()

    asyncio.run(go())


def test_files_that_were_read_are_not_kept_in_mind():
    async def go():
        async with Store() as store:
            clients = S3Clients()
            clients.start()
            async with clients.get(*config(store.url)) as client:
                for _ in range(20):
                    await (await client.get_object(Bucket="bucket", Key="file"))["Body"].read()
                assert len(client._bodies) == 1
            await clients.stop()

    asyncio.run(go())


def busy_connections(clients):
    """How many connections to the store are in use, by all shared clients."""
    n = 0
    for entry in clients._entries.values():
        for session in entry.client._endpoint.http_session._sessions.values():
            n += len(session.connector._acquired)
    return n


def test_a_file_that_is_not_read_to_its_end_gives_its_connection_back():
    async def go():
        async with Store() as store:
            clients = S3Clients()
            clients.start()
            for _ in range(3):
                async with clients.get(*config(store.url)) as client:
                    response = await client.get_object(Bucket="bucket", Key="large")
                    assert await response["Body"].read(10) == b"x" * 10
                    assert busy_connections(clients) == 1
                assert busy_connections(clients) == 0
            with pytest.raises(ValueError):
                async with clients.get(*config(store.url)) as client:
                    await client.get_object(Bucket="bucket", Key="large")
                    await client.get_object(Bucket="bucket", Key="large")
                    assert busy_connections(clients) == 2
                    raise ValueError
            assert busy_connections(clients) == 0
            await clients.stop()

    asyncio.run(go())


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_a_file_sent_by_the_server(made, method):
    async def go():
        async with Store() as store:
            clients = S3Clients()
            clients.start()

            async def send_file(request):
                return FSFileResponse(clients.get(*config(store.url)), "bucket", "file")

            app = Starlette(routes=[Route("/f", send_file, methods=["GET", "HEAD"])])
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://x") as client:
                for _ in range(20):
                    r = await client.request(method, "/f")
                    assert r.status_code == 200 and r.headers["content-length"] == str(len(BODY))
                    assert r.content == (BODY if method == "GET" else b"")
            assert len(made) == 1 and busy_connections(clients) == 0
            await clients.stop()

    asyncio.run(go())
