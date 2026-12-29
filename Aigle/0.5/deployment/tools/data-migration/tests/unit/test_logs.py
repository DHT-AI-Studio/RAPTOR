import io
import json

from app.logs import Log, user_ref


def _line(**fields) -> dict:
    out = io.StringIO()
    Log("r1", stream=out).event("e", **fields)
    return json.loads(out.getvalue())


def test_credentials_and_content_never_reach_the_log():
    line = _line(password="hunter2", SRC_PG_PASSWORD="p", api_key="k", text="secret words", embedding=[0.1],
                 snapshot="{...}", counts={"Chunk": 3, "token": "t"})
    raw = json.dumps({k: v for k, v in line.items() if k != "ts"})   # the timestamp can hold "0.1" itself
    for leaked in ("hunter2", "secret words", "0.1", "{...}"):
        assert leaked not in raw
    assert line["counts"] == {"Chunk": 3, "token": "<redacted>"}


def test_credentials_inside_urls_are_masked():
    line = _line(why="connect failed: postgresql://raptor:s3cr3t@db:5432/x")  # trufflehog:ignore
    assert "s3cr3t" not in line["why"] and "postgresql://<redacted>@db:5432/x" in line["why"]
    line = _line(why="redis down: redis://:s3cr3t@redis:6379/0")     # a password with no user name
    assert "s3cr3t" not in line["why"] and "redis://<redacted>@redis:6379/0" in line["why"]


def test_long_values_are_cut():
    assert len(_line(why="x" * 5000)["why"]) < 400


def test_user_ref_hides_the_id():
    ref = user_ref("0b6c1d2e-0000-4000-8000-000000000001")
    assert ref.startswith("u:") and "0b6c" not in ref and ref == user_ref("0b6c1d2e-0000-4000-8000-000000000001")
    assert user_ref(None) is None


def test_the_log_file_gets_the_same_lines(tmp_path):
    log = Log("r1", tmp_path / "x" / "run.log.jsonl", stream=io.StringIO())
    log.event("a", n=1)
    log.event("b", n=2)
    log.close()
    lines = (tmp_path / "x" / "run.log.jsonl").read_text().splitlines()
    assert [json.loads(x)["event"] for x in lines] == ["a", "b"]
