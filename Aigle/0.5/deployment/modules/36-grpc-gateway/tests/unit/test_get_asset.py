"""GetAsset: metadata and a presigned URL for an asset, without transferring the file."""
from __future__ import annotations

import logging

import grpc
import httpx
import pytest
from conftest import authz_http_client, identity_http_client, make_token
from fastapi import HTTPException
from raptor.v1 import raptor_pb2, raptor_pb2_grpc
from server import build_server

OWNER = "owner-user"
PATH, KEY, VERSION = "video/mp4/clip", "video/mp4/clip/clip.mp4", "v1"
SIGNATURE = "s3cr3t-signature"
URL = f"http://store/bucket/clip.mp4?X-Amz-Expires=86400&X-Amz-Signature={SIGNATURE}"


class _Storage:
    """The asset service as one user sees it: only OWNER has the asset."""

    async def download_asset(self, asset_path, version_id, user, return_file_content=False):
        if (user.user_id, asset_path, version_id) != (OWNER, PATH, VERSION):
            raise HTTPException(status_code=404, detail="not found")
        return {"metadata": {"primary_filename": "clip.mp4"}, "primary_file": {"content_type": "video/mp4"}}

    async def get_presign_url(self, key, version_id, user):
        if (user.user_id, key, version_id) != (OWNER, KEY, VERSION):
            raise HTTPException(status_code=404, detail="not found")
        return URL


class _Store:
    """Object storage behind the presigned URL."""

    def __init__(self, answer=None):
        self.requests: list[httpx.Request] = []
        self.answer = answer or httpx.Response(
            206, headers={"content-range": "bytes 0-0/39958931", "content-type": "application/octet-stream"},
            content=b"x",
        )

    def handler(self, request):
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def _get(store: _Store, asset_path=PATH, version_id=VERSION, sub=OWNER):
    server = build_server(
        identity_http_client=identity_http_client(),
        authz_http_client=authz_http_client(),
        storage_service=_Storage(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(store.handler)),
    )
    port = server.add_insecure_port("localhost:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
            return await raptor_pb2_grpc.RaptorServiceStub(channel).GetAsset(
                raptor_pb2.GetAssetRequest(asset_path=asset_path, version_id=version_id),
                metadata=(("authorization", f"Bearer {make_token(sub)}"),),
            )
    finally:
        await server.stop(grace=None)


async def _get_error(store: _Store, **kwargs) -> grpc.aio.AioRpcError:
    with pytest.raises(grpc.aio.AioRpcError) as caught:
        await _get(store, **kwargs)
    return caught.value


@pytest.mark.asyncio
async def test_the_platform_asset_path_returns_the_metadata_and_asks_for_one_byte_only():
    store = _Store()
    asset = await _get(store)
    assert asset == raptor_pb2.AssetMetadata(
        asset_path=PATH, version_id=VERSION, content_type="video/mp4", size_bytes=39958931, download_url=URL
    )
    assert [(r.method, r.headers["range"]) for r in store.requests] == [("GET", "bytes=0-0")]


@pytest.mark.asyncio
async def test_the_full_object_key_resolves_too_with_an_unknown_content_type():
    asset = await _get(_Store(), asset_path=KEY)
    assert (asset.asset_path, asset.size_bytes, asset.download_url) == (KEY, 39958931, URL)
    assert asset.content_type == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [{"asset_path": "video/mp4/nothing"}, {"version_id": "no-such-version"}, {"sub": "someone-else"},
     {"sub": "someone-else", "asset_path": KEY}],
    ids=["missing-asset", "missing-version", "another-users-asset", "another-users-key"],
)
async def test_an_asset_the_caller_cannot_see_is_not_found(kwargs):
    store = _Store()
    err = await _get_error(store, **kwargs)
    assert err.code() == grpc.StatusCode.NOT_FOUND
    assert store.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"asset_path": ""}, {"version_id": ""}], ids=["no-path", "no-version"])
async def test_both_identifiers_are_required(kwargs):
    assert (await _get_error(_Store(), **kwargs)).code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_an_empty_object_has_size_zero():
    asset = await _get(_Store(httpx.Response(416, headers={"content-range": "bytes */0"})))
    assert asset.size_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (httpx.Response(404), grpc.StatusCode.NOT_FOUND),
        (httpx.Response(403), grpc.StatusCode.UNAVAILABLE),
        (httpx.Response(500), grpc.StatusCode.UNAVAILABLE),
        (httpx.Response(206), grpc.StatusCode.UNAVAILABLE),  # no Content-Range, so no size
        (httpx.ReadTimeout(URL), grpc.StatusCode.DEADLINE_EXCEEDED),
        (httpx.ConnectError(URL), grpc.StatusCode.UNAVAILABLE),
    ],
    ids=["404", "403", "500", "no-size", "timeout", "unreachable"],
)
async def test_storage_failures_never_carry_the_url_to_the_caller_or_the_log(answer, code, caplog):
    with caplog.at_level(logging.DEBUG):
        err = await _get_error(_Store(answer))
    assert err.code() == code
    assert SIGNATURE not in err.details()
    assert SIGNATURE not in caplog.text


@pytest.mark.asyncio
async def test_a_successful_lookup_does_not_log_the_url(caplog):
    with caplog.at_level(logging.DEBUG):
        await _get(_Store())
    assert "HTTP Request: GET http://store/bucket/clip.mp4?<redacted>" in caplog.text
    assert SIGNATURE not in caplog.text
