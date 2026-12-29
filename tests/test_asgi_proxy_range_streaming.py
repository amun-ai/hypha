"""The S3 proxy must stream large Range (206) responses, not buffer them.

determine_outgoing_streaming() returned False for every status except 200, so
``Range: bytes=0-`` on a huge object was read whole into server memory.
Everything here is a real HTTP exchange: client -> uvicorn(proxy) -> uvicorn(upstream).
"""

import asyncio
import socket

import aiohttp
import pytest
import uvicorn

from hypha.utils.asgi_proxy import ProxyConfig, ProxyContext, make_simple_proxy_app

pytestmark = pytest.mark.asyncio

CHUNK = b"x" * (256 * 1024)
MB = 1024 * 1024


class Upstream:
    """Range-serving ASGI app recording how many bytes the proxy has pulled."""

    def __init__(self, size):
        self.size = size
        self.sent = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return
        assert dict(scope["headers"]).get(b"range"), "proxy must forward Range"
        await send(
            {
                "type": "http.response.start",
                "status": 206,
                "headers": [
                    (b"content-length", str(self.size).encode()),
                    (
                        b"content-range",
                        f"bytes 0-{self.size - 1}/{self.size}".encode(),
                    ),
                    (b"content-type", b"application/octet-stream"),
                ],
            }
        )
        while self.sent < self.size:
            chunk = CHUNK[: self.size - self.sent]
            self.sent += len(chunk)
            await send(
                {
                    "type": "http.response.body",
                    "body": chunk,
                    "more_body": self.sent < self.size,
                }
            )


async def _serve(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    return server, task, f"http://127.0.0.1:{sock.getsockname()[1]}"


def _proxy_for(url):
    class Config(ProxyConfig):
        def get_upstream_url(self, *, scope):
            return url + scope["path"]

    return make_simple_proxy_app(ProxyContext(config=Config()))


async def _stop(*servers):
    for server, task in servers:
        server.should_exit = True
        server.force_exit = True
        await task


async def test_large_range_is_streamed_with_backpressure():
    """A client that stops reading must stop the proxy from pulling more data."""
    size = 300 * MB
    upstream = Upstream(size)
    up_server, up_task, up_url = await _serve(upstream)
    px_server, px_task, px_url = await _serve(_proxy_for(up_url))

    async with aiohttp.ClientSession(read_bufsize=64 * 1024) as session:
        async with session.get(
            f"{px_url}/big.pt", headers={"Range": "bytes=0-"}
        ) as resp:
            assert resp.status == 206
            assert resp.headers["Content-Range"] == f"bytes 0-{size - 1}/{size}"
            assert int(resp.headers["Content-Length"]) == size
            await resp.content.readexactly(1024)
            await asyncio.sleep(2)
            # Kernel socket buffers hold a few MB; the whole object must not be pulled.
            assert upstream.sent < size / 3, f"proxy pulled {upstream.sent} bytes"

            received = 1024
            async for chunk in resp.content.iter_chunked(MB):
                received += len(chunk)
            assert received == size

    await _stop((px_server, px_task), (up_server, up_task))


async def test_small_range_is_complete():
    size = 100_000
    up_server, up_task, up_url = await _serve(Upstream(size))
    px_server, px_task, px_url = await _serve(_proxy_for(up_url))
    async with aiohttp.ClientSession() as session:
        async with session.get(
            f"{px_url}/small.bin", headers={"Range": f"bytes=0-{size - 1}"}
        ) as resp:
            assert resp.status == 206
            assert len(await resp.read()) == size
    await _stop((px_server, px_task), (up_server, up_task))


async def test_no_total_deadline_on_streamed_downloads():
    """A total deadline would truncate a streamed response to a slow client."""
    session = ProxyContext(config=ProxyConfig()).create_session()
    assert session.timeout.total is None
    assert session.timeout.sock_read == 30  # a dead upstream is still detected
    await session.close()
