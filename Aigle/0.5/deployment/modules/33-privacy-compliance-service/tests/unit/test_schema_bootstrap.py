"""raptor_pg runs exactly module 03's privacy_compliance sections, without psql meta-commands."""
import asyncio
from pathlib import Path

import pytest
from raptor_pg import apply_sql_dir, sections_for

SQL_DIR = Path(__file__).resolve().parents[3] / "03-database" / "init" / "postgresql"
needs_03 = pytest.mark.skipif(not SQL_DIR.is_dir(), reason="module 03 is not checked out next to this module")


def test_sections_for_picks_only_the_named_database():
    sql = "CREATE DATABASE x;\n\\connect a\nCREATE TABLE t1 (i int);\n\\connect b\nCREATE TABLE t2 (i int);\n\\c a\nSELECT 1;\n"
    assert sections_for(sql, "a") == ["CREATE TABLE t1 (i int);", "SELECT 1;"]
    assert sections_for(sql, "c") == []


def test_meta_command_lines_are_dropped():
    sql = "\\connect a\nSELECT 1;\n  \\set x 1\nSELECT 2;\n"
    assert sections_for(sql, "a") == ["SELECT 1;\nSELECT 2;"]


@needs_03
def test_applies_every_privacy_compliance_section_of_module_03_in_order():
    ran: list[str] = []

    class Conn:
        async def execute(self, sql):
            ran.append(sql)

    count = asyncio.run(apply_sql_dir(Conn(), SQL_DIR, "privacy_compliance"))
    assert count == len(ran) >= 9
    joined = "\n".join(ran)
    for table in ("gdpr_erasure_jobs", "gdpr_consent_history", "gdpr_access_log", "gdpr_restriction_log",
                  "gdpr_objection_log", "gdpr_retention_policies", "gdpr_retention_log", "gdpr_legal_holds",
                  "ccpa_request_log"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in joined
    assert "benchmark_schemas" not in joined
    assert not any(line.lstrip().startswith("\\") for line in joined.splitlines())


def test_missing_directory_is_skipped(tmp_path):
    assert asyncio.run(apply_sql_dir(object(), tmp_path / "nope", "privacy_compliance")) == 0
