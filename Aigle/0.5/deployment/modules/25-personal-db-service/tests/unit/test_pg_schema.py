"""pg_schema.DDL is the personal_db section of module 03's 001_init.sql, statement for statement."""
import re
from pathlib import Path

import pytest
from app.services.pg_schema import DDL

INIT_SQL = Path(__file__).resolve().parents[3] / "03-database" / "init" / "postgresql" / "001_init.sql"


def _statements(sql: str) -> list[str]:
    sql = re.sub(r"--[^\n]*", "", sql)
    return [" ".join(s.split()) for s in sql.split(";") if s.strip()]


@pytest.mark.skipif(not INIT_SQL.exists(), reason="module 03 is not checked out next to this module")
def test_ddl_matches_module_03():
    section = INIT_SQL.read_text(encoding="utf-8").split("\\connect personal_db", 1)[1].split("\\connect", 1)[0]
    assert _statements(DDL) == _statements(section)
