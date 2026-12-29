"""measure: volumes without ids or content."""
import json
import time

from app import measure, rehearsal

U = rehearsal.Users("m1")


async def test_memvid_counts_files_bytes_and_sessions_by_kind(tmp_path):
    rehearsal.seed_memvid(tmp_path, U, time.time())
    out = await measure.memvid(tmp_path, None)
    assert out["user_directories"] == 5
    assert out["files"] == {"session": 16, "long_term": 2, "media": 2, "lock": 2}
    assert out["sessions"] == 3 + 4                       # alice s1, s2, s3; t1 for the four others
    assert out["bytes_total"] == sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())
    assert U.src("alice") not in json.dumps(out)


async def test_keycloak_counts_accounts_without_naming_anyone(tmp_path):
    (tmp_path / "rhm1-realm.json").write_text(json.dumps(rehearsal.keycloak_export(U, "rhm1")))
    out = await measure.keycloak(tmp_path, "rhm1")
    assert (out["accounts"], out["service_accounts"], out["with_password"]) == (5, 1, 5)
    assert out["with_consent_attributes"] == 5
    assert out["attribute_names"]["gdpr_consent_memory"] == 5
    assert "rh-alice" not in json.dumps(out) and U.src("alice") not in json.dumps(out)


async def test_the_arcadedb_survey_names_no_database(monkeypatch, capsys):
    from app import __main__ as cli

    class FakeArcade:
        def __init__(self, *a):
            pass

        async def list_databases(self):
            return ["user_0b6c-secret-sub", "user_other", "system"]

        async def types(self, db):
            return {"Chunk": "vertex"}

        async def count(self, db, t):
            return {"user_0b6c-secret-sub": 7, "user_other": 0}[db]

        async def close(self):
            pass
    monkeypatch.setattr(cli, "Arcade", FakeArcade)
    monkeypatch.setenv("SRC_ARCADEDB_URL", "http://arcade")
    assert await cli.cmd_measure(cli.parser().parse_args(["measure"])) == 0
    out = capsys.readouterr().out
    assert "secret-sub" not in out and "user_other" not in out
    survey = json.loads(out)["arcadedb"]
    assert (survey["databases"], survey["records_total"], survey["empty_databases"]) == (2, 7, 1)
