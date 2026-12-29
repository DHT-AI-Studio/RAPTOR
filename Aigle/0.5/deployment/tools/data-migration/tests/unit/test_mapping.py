from pathlib import Path

import pytest
from app.mapping import Mapping, MappingError, db_name_for, load, parse

U1 = "0b6c1d2e-0000-4000-8000-000000000001"
U2 = "0b6c1d2e-0000-4000-8000-000000000002"
V1 = "7f21aaaa-0000-4000-8000-0000000000a1"
V2 = "7f21aaaa-0000-4000-8000-0000000000a2"


def test_a_valid_file_maps_one_to_one():
    pairs = parse(f"# comment\nsource_user_id,target_user_id\n{U1},{V1}\n\n{U2},{V2}\n")
    assert pairs == {U1: V1, U2: V2}


def test_db_name_matches_module_25():
    assert db_name_for(U1) == "user_0b6c1d2e_0000_4000_8000_000000000001"
    assert db_name_for("--x--") == "user_x"


@pytest.mark.parametrize("text, problem", [
    ("source,target\na,b\n", "first line"),
    (f"source_user_id,target_user_id\n{U1},{V1}\n{U1},{V2}\n", "more than once"),
    (f"source_user_id,target_user_id\n{U1},{V1}\n{U2},{V1}\n", "share one tenant"),
    ("source_user_id,target_user_id\na-b,x1\na_b,x2\n", "share the database name"),
    ("source_user_id,target_user_id\nx1,a-b\nx2,a_b\n", "share the database name"),
    ("source_user_id,target_user_id\n../etc,x1\n", "not a valid user id"),
    ("source_user_id,target_user_id\nx1,x2,ws\n", "expected 2 columns"),
])
def test_files_that_could_broaden_access_are_refused(text, problem):
    with pytest.raises(MappingError) as e:
        parse(text)
    assert any(problem in p for p in e.value.problems)


def test_every_problem_is_reported_at_once():
    with pytest.raises(MappingError) as e:
        parse(f"source_user_id,target_user_id\n{U1},{V1}\n{U1},{V2}\n{U2},{V1}\n")
    assert len(e.value.problems) == 2


def test_load_records_the_file_hash(tmp_path: Path):
    f = tmp_path / "m.csv"
    f.write_text(f"source_user_id,target_user_id\n{U1},{V1}\n", encoding="utf-8")
    m = load(f)
    assert m.target(U1) == V1 and m.target(U2) is None and len(m.sha256) == 64
    assert m.source_for_db() == {db_name_for(U1): U1}


def test_restrict_refuses_users_not_in_the_mapping():
    m = Mapping({U1: V1, U2: V2}, "x")
    assert m.restrict([U1]).pairs == {U1: V1}
    with pytest.raises(MappingError):
        m.restrict(["nobody"])


# ── users left out by decision ─────────────────────────────────────────────────

def test_a_user_with_no_target_and_a_note_is_left_out():
    from app.mapping import parse_file
    pairs, excluded = parse_file(f"source_user_id,target_user_id,note\n{U1},{V1},\nmy_test,,test data\n")
    assert pairs == {U1: V1} and excluded == {"my_test": "test data"}


def test_a_user_left_out_needs_a_note():
    with pytest.raises(MappingError, match="needs a note"):
        parse(f"source_user_id,target_user_id,note\n{U1},{V1},\nmy_test,,\n")


def test_without_the_note_column_an_empty_target_cannot_be_written():
    with pytest.raises(MappingError):
        parse("source_user_id,target_user_id\nmy_test,\n")


def test_a_user_cannot_be_both_mapped_and_left_out():
    with pytest.raises(MappingError, match="more than once"):
        parse(f"source_user_id,target_user_id,note\n{U1},{V1},\n{U1},,test\n")


def test_a_pilot_cannot_name_a_user_left_out(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text(f"source_user_id,target_user_id,note\n{U1},{V1},\nmy_test,,test data\n")
    m = load(f)
    assert m.excluded == {"my_test": "test data"} and m.excluded_db_names() == {"user_my_test": "my_test"}
    with pytest.raises(MappingError, match="leaves out"):
        m.restrict(["my_test"])
    assert m.restrict([U1]).excluded == {"my_test": "test data"}    # still known to the pilot's stores


def test_a_pilot_knows_the_mapped_users_it_does_not_take():
    """--users: the other mapped users are decided, just not in this run -- not unresolved (found in the pilot
    to 160, where every other mapped user's database and MemVID directory was reported unresolved)."""
    m = Mapping({"a": "a5", "b": "b5", "c": "c5"}, "x", excluded={"t": "test data"})
    assert m.outside_run() == set()
    assert m.restrict(["a"]).outside_run() == {"b", "c"}
