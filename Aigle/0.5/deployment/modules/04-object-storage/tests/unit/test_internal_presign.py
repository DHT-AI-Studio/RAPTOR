"""In-cluster download URLs: re-signed for the internal S3 host, only when asked for."""
from urllib.parse import parse_qs, urlparse

import pytest
from asset_management.client import AssetManager
from asset_management.config import settings
from asset_management.object_store import ObjectStore
from conftest import _FakeDB, _FakeSearchSync

PUBLIC = "http://raptor_open_api.example:8333/lakefs/data/gabc123/obj456?X-Amz-Signature=public"


@pytest.fixture
def _signing(monkeypatch):
    monkeypatch.setattr(settings, "s3_internal_url", "http://raptor-seaweedfs-s3:8333")
    monkeypatch.setattr(settings, "lakefs_pre_signed_expiry", "20m")
    monkeypatch.setattr(settings, "aws_access_key", "AKIATEST")
    monkeypatch.setattr(settings, "aws_secret_key", "secret")


def test_to_internal_url_resigns_for_the_internal_host(_signing):
    url = ObjectStore.__new__(ObjectStore).to_internal_url(PUBLIC)
    parsed, query = urlparse(url), parse_qs(urlparse(url).query)
    assert parsed.netloc == "raptor-seaweedfs-s3:8333"
    assert parsed.path == "/lakefs/data/gabc123/obj456"
    assert query["X-Amz-SignedHeaders"] == ["host"]
    assert query["X-Amz-Expires"] == ["1200"]
    assert query["X-Amz-Credential"][0].startswith("AKIATEST/")
    assert query["X-Amz-Signature"] != ["public"]


class _Store:
    async def batch_generate_presigned_urls(self, asset_path, items):
        return {(f, v): {"url": PUBLIC, "content_type": "video/mp4"} for f, v in items}

    def to_internal_url(self, url):
        return ObjectStore.to_internal_url(ObjectStore.__new__(ObjectStore), url)


@pytest.mark.parametrize("internal,host", [(False, "raptor_open_api.example:8333"), (True, "raptor-seaweedfs-s3:8333")])
@pytest.mark.asyncio
async def test_retrieve_asset_returns_internal_urls_only_when_asked(_signing, internal, host):
    mgr = AssetManager(object_store=_Store(), search_sync=_FakeSearchSync(), db=_FakeDB("active"))
    result = await mgr.retrieve_asset("u", "b", "video/mp4/foo", "v1", internal=internal)
    assert urlparse(result["primary_file"]["url"]).netloc == host
