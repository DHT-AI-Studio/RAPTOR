"""MemVID end to end through the CLI: real Redis for the session index, temporary directories as roots."""
from __future__ import annotations

import json

import asyncpg
import pytest
from app import __main__ as cli
from app import memvid

pytestmark = pytest.mark.asyncio


async def run(*argv: str) -> int:
    ns = cli.parser().parse_args(list(argv))
    return await (cli.cmd_run if ns.command == "run" else cli.cmd_reconcile)(ns)


def report(ds, mode: str) -> dict:
    newest = max(ds.reports.glob(f"*.{mode}.json"), key=lambda p: p.stat().st_mtime_ns)
    return json.loads(newest.read_text(encoding="utf-8"))["memvid"]


def users(rep: dict) -> dict[str, dict]:
    return {u["source_user"].split("-src-")[1]: u for u in rep["users"]}


async def test_memvid_plan_run_reconcile_and_rerun(mv_dataset):
    ds, _src_root, dst_root, _src_redis, dst_redis = mv_dataset
    args = ("--stores", "memvid")
    assert await run(*ds.args("run", "--dry-run", *args)) == 2                    # erin is unmapped
    plan = report(ds, "dry_run")
    assert plan["retention_days"] == 365
    assert plan["unresolved_directories"] == [f"user_{ds.users.src('erin')}"]
    u = users(plan)
    assert (u["carol"]["status"], u["dave"]["status"]) == ("prohibited", "blocked")
    assert (u["alice"]["files"], u["alice"]["excluded"], u["alice"]["index_rebuilt"]) == (10, {"expired": 2, "lock_file": 2}, 1)
    assert not any(dst_root.iterdir()) and await dst_redis.keys(f"memory:*rh{ds.tag}-*") == []

    await run(*ds.args("run", *args))
    u = users(report(ds, "run"))
    assert u["alice"]["status"] == u["bob"]["status"] == "done"
    alice = ds.users.dst("alice")
    listed = await dst_redis.zrange(f"memory:sessions:{alice}", 0, -1)
    assert sorted(listed) == ["s1", "s3"]                                        # what Module 26 lists
    assert await dst_redis.get(f"memory:session:{alice}:s1:turn_count") == "4"
    assert not (dst_root / f"user_{ds.users.dst('carol')}").exists()
    assert await run(*ds.args("reconcile", *args)) == 0

    await run(*ds.args("run", "--resync", *args))
    u = users(report(ds, "run"))
    assert (u["alice"]["migrated"], u["alice"]["unchanged"]) == (0, 10)
    assert len(await dst_redis.zrange(f"memory:sessions:{alice}", 0, -1)) == 2
    assert (dst_root / f"user_{alice}" / memvid.LEDGER_FILE).exists()


async def _set_policy(ds, days: int) -> None:
    pg = ds.src_pg
    conn = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database=pg.database("privacy_compliance"))
    try:
        await conn.execute("UPDATE gdpr_retention_policies SET retention_days = $1 WHERE data_category = 'memvid_sessions'", days)
    finally:
        await conn.close()


async def test_a_zero_day_policy_end_to_end(mv_dataset):
    ds, _src_root, dst_root, _src_redis, dst_redis = mv_dataset
    await _set_policy(ds, 0)
    args = ("--stores", "memvid", "--users", ds.users.src("alice"))
    flag = "--memvid-retention-zero-expires"
    alice = ds.users.dst("alice")
    alice_dir = dst_root / f"user_{alice}"

    # the plan shows what would be left out, and is not a success until someone confirms it
    assert await run(*ds.args("run", "--dry-run", *args)) == 2
    zero = report(ds, "dry_run")["retention_zero"]
    assert zero["confirmed"] is False and zero["users"] == 1 and zero["sessions"] > 0 and zero["bytes"] > 0
    assert await run(*ds.args("run", "--dry-run", flag, *args)) == 0

    # nothing runs without the confirmation
    for command in ("run", "reconcile"):
        with pytest.raises(SystemExit, match=flag):
            await run(*ds.args(command, *args))
    assert not alice_dir.exists()

    # confirmed: no session moves, the stores without retention do
    assert await run(*ds.args("run", flag, *args)) == 0
    moved = [p.relative_to(alice_dir).as_posix() for p in alice_dir.rglob("*") if p.is_file()]
    assert not any(memvid.kind_of(rel) == "session" for rel in moved)
    assert any(memvid.kind_of(rel) == "long_term" for rel in moved)
    assert await dst_redis.zrange(f"memory:sessions:{alice}", 0, -1) == []
    assert users(report(ds, "run"))["alice"]["excluded"]["retention_zero"] > 0
    assert await run(*ds.args("reconcile", flag, *args)) == 0

    # a session in the target anyway fails reconcile
    stray = alice_dir / "session_s1_0.mv2"
    stray.write_bytes(b"x")
    assert await run(*ds.args("reconcile", flag, *args)) == 2
    stray.unlink()

    # the source kept them: a corrected policy and --resync bring them over
    await _set_policy(ds, 365)
    assert await run(*ds.args("run", "--resync", *args)) == 0
    assert sorted(await dst_redis.zrange(f"memory:sessions:{alice}", 0, -1)) == ["s1", "s3"]
    assert await run(*ds.args("reconcile", *args)) == 0
