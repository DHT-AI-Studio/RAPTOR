"""Module 04 end to end: lakeFS history restored with the same commit ids, only allowed objects copied."""
from __future__ import annotations

import json

import asyncpg
import pytest
from app import __main__ as cli
from app import config, measure

pytestmark = pytest.mark.asyncio


async def run(*argv: str) -> int:
    ns = cli.parser().parse_args(list(argv))
    return await (cli.cmd_run if ns.command == "run" else cli.cmd_reconcile)(ns)


def report(ds, mode: str) -> dict:
    newest = max(ds.reports.glob(f"*.{mode}.json"), key=lambda p: p.stat().st_mtime_ns)
    return json.loads(newest.read_text(encoding="utf-8"))


async def test_objects_move_with_their_commit_ids_and_nothing_prohibited(obj_dataset):
    ds, lf, s3, v = obj_dataset
    alice = ds.users.src("alice")
    assert await run(*ds.args("run", "--dry-run", "--stores", "objects")) == 2      # erin's file is held back
    o = report(ds, "dry_run")["objects"]
    assert (o["objects"], o["files"]) == (6, 6)          # clip, its face, report, 2 photo versions, bob's file
    assert o["excluded"] == {"destroyed": 1, "expired": 1, "restricted": 1}
    assert o["stopped_users"] == {ds.users.src("erin"): 1} and o["unattributed_objects"] == 5
    assert o["refs"] == {}
    assert not [k for k in (await _keys(s3, lf.bucket, "dst/"))]

    await run(*ds.args("run", "--stores", "objects", "postgres", "--restore-refs"))
    rep = report(ds, "run")
    assert rep["objects"]["status"] == "done" and rep["objects"]["migrated"] == 6
    assert rep["objects"]["refs"]["status"] == "restored"
    # same commit ids on v0.5: the stored version_ids keep working
    assert await lf.get(lf.dst_repo, v["videos/clip1/clip1.mp4"], "videos/clip1/clip1.mp4") == 200
    assert await lf.get(lf.dst_repo, v["videos/clip1/face_t1.jpg"], "videos/clip1/face_t1.jpg") == 200
    first_photo = [k for k in v if k.startswith(f"identity/{alice}/")]
    assert await lf.get(lf.dst_repo, "main", first_photo[0]) == 200
    # not copied: erased (unattributed), destroyed, expired, restricted, unmapped
    for path in ("documents/c1/c1.txt", "documents/old/old.pdf", "documents/expired/exp.pdf",
                 "documents/d1/d1.txt", "documents/e1/e1.txt"):
        assert await lf.get(lf.dst_repo, v[path], path) == 410, path
    rows = await _rows(ds.dst_pg, "SELECT asset_path, branch FROM commit_history ORDER BY asset_path")
    assert rows == [("documents/b1", ds.users.dst("bob")), ("documents/report", ds.users.dst("alice")),
                    ("videos/clip1", ds.users.dst("alice"))]
    tables = {t["store"]: t for t in rep["postgres"]}
    assert tables["asset_management.commit_history"]["excluded"] == {"destroyed": 1, "expired": 1, "restricted": 1}
    audit = await _rows(ds.dst_pg, "SELECT username, branch FROM audit_log ORDER BY username")
    assert (ds.users.src("carol"), ds.users.src("carol")) in audit              # erased: a legal record, original id

    assert await run(*ds.args("reconcile", "--stores", "objects")) == 0
    assert report(ds, "reconcile")["objects"]["history_restored"]

    survey = await measure.objects(*cli._lakefs_clients(_cfg()), ds.src_pg)
    assert survey["data_objects"] == 11 and survey["metadata_objects"] > 0
    assert survey["commit_history_by_status"] == {"active": 4, "archived": 2, "destroyed": 1}

    await run(*ds.args("run", "--stores", "objects", "--restore-refs"))
    again = report(ds, "run")["objects"]
    assert (again["migrated"], again["unchanged"], again["refs"]["status"]) == (0, 6, "unchanged")


async def _keys(s3, bucket: str, prefix: str) -> list[str]:
    return [o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for o in p.get("Contents", [])]


async def _rows(pg, sql: str) -> list[tuple]:
    conn = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database=pg.database("asset_management"))
    try:
        return [tuple(r) for r in await conn.fetch(sql)]
    finally:
        await conn.close()


def _cfg():
    return config.load().src_lakefs
