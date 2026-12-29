"""How files are sent: what is compressed, and what the S3 proxy asks the store for.

No server and no store are needed.
"""
import asyncio
import datetime
import gzip
from unittest import mock

import aiohttp.web
import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Mount, Route
from starlette_compress import CompressMiddleware

from hypha.s3 import FSFileResponse

MB = 1024 * 1024
DATA = b"abcdefgh" * (2 * MB // 8)


class Store:
    """Stands in for the S3 client."""

    def __init__(self, data):
        self.data = data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get_object(self, Bucket, Key):
        data = self.data

        class Body:
            def iter_chunks(self, chunk_size):
                async def chunks():
                    for i in range(0, len(data), chunk_size):
                        yield data[i : i + chunk_size]

                return chunks()

        return {
            "ContentLength": len(data),
            "LastModified": datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
            "ETag": '"x"',
            "Body": Body(),
        }


def fetch(name, data, **kwargs):
    async def go():
        async def send_file(request):
            return FSFileResponse(Store(data), "bucket", f"some/folder/{name}", **kwargs)

        app = Starlette(routes=[Route("/f", send_file)])
        app.add_middleware(CompressMiddleware, minimum_size=1000, gzip_level=1)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
            return await client.get("/f", headers={"accept-encoding": "gzip"})

    return asyncio.run(go())


@pytest.mark.parametrize("name", ["weights.pt", "image.npy", "model.safetensors", "c/0/0/1"])
def test_weights_and_arrays_are_not_compressed(name):
    r = fetch(name, DATA)
    assert r.content == DATA
    assert "content-encoding" not in r.headers
    assert r.headers["content-type"].startswith("application/")  # some systems know one for .pt
    assert r.headers["content-length"] == str(len(DATA))


def test_large_unknown_file_is_binary_data():
    r = fetch("file.unknown-kind", DATA)
    assert r.content == DATA and "content-encoding" not in r.headers
    assert r.headers["content-type"] == "application/octet-stream"


@pytest.mark.parametrize("name", ["notes.unknown-kind", "LICENSE"])
def test_small_unknown_file_is_still_text(name):
    r = fetch(name, DATA[:5000])
    assert r.content == DATA[:5000]
    assert r.headers["content-type"].startswith("text/plain")
    assert r.headers["content-encoding"] == "gzip"


def test_the_limit():
    assert fetch("a.unknown-kind", DATA[:MB]).headers["content-type"].startswith("text/plain")
    assert fetch("a.unknown-kind", DATA[: MB + 1]).headers["content-type"] == "application/octet-stream"


def test_large_known_text_is_still_compressed():
    r = fetch("table.json", DATA)
    assert r.headers["content-encoding"] == "gzip" and r.content == DATA


def test_a_kind_given_by_the_caller_stays():
    r = fetch("weights.unknown-kind", DATA, media_type="text/plain")
    assert r.headers["content-type"].startswith("text/plain")


def test_the_name_given_by_the_caller_decides():
    assert fetch("x", DATA, filename="table.json").headers["content-type"] == "application/json"
    assert fetch("x.json", DATA, filename="x.unknown-kind").headers["content-type"] == "application/octet-stream"


@pytest.mark.parametrize("asked, compressed", [(None, False), ("identity", False), ("gzip", True)])
def test_the_s3_proxy_asks_the_store_only_for_what_the_client_accepts(asked, compressed):
    """The store here compresses when it is asked to."""
    from hypha.s3 import S3Controller

    async def go():
        seen, hosts = [], []

        async def answer(request):
            if not request.path.endswith("image.npy"):
                return aiohttp.web.Response()  # what the controller asks for at its start
            seen.append(request.headers.get("accept-encoding"))
            hosts.append(request.headers["host"])
            if "gzip" in (seen[-1] or ""):
                return aiohttp.web.Response(body=gzip.compress(DATA), headers={"content-encoding": "gzip"})
            return aiohttp.web.Response(body=DATA)

        web = aiohttp.web.Application()
        web.router.add_route("*", "/{path:.*}", answer)
        runner = aiohttp.web.AppRunner(web)
        await runner.setup()
        site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = "http://127.0.0.1:%d" % site._server.sockets[0].getsockname()[1]
        mounted = {}

        class ServerStore:
            public_base_url = "http://x"

            def __getattr__(self, name):  # anything else of the store: does nothing
                return lambda *args, **kwargs: mock.MagicMock()

            def mount_app(self, path, app, name, *args, **kwargs):
                mounted[path] = app

        await asyncio.to_thread(  # it speaks to the store at its start, and waits for it
            S3Controller,
            ServerStore(),
            endpoint_url=url,
            access_key_id="a",
            secret_access_key="b",
            enable_s3_proxy=True,
        )
        app = Starlette(routes=[Mount("/s3", app=mounted["/s3"])])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://x") as client:
            request = client.build_request("GET", "/s3/bucket/image.npy")
            del request.headers["accept-encoding"]
            if asked:
                request.headers["accept-encoding"] = asked
            r = await client.send(request)
        await runner.cleanup()
        assert r.content == DATA
        assert ("content-encoding" in r.headers) == compressed
        assert ("gzip" in (seen[0] or "")) == compressed
        assert hosts == [url[len("http://") :]]  # signed links need the name of the store here

    asyncio.run(go())
