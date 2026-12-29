import pytest
from app.mapping import MappingError, db_name_for, parse_file


def test_db_name_for_normalizes_the_id():
    assert db_name_for("abc-123") == "user_abc_123"
    assert db_name_for("a.b") == "user_a_b"


def test_parse_reads_the_pairs():
    pairs, excluded = parse_file("source_user_id,target_user_id\na,a5\n")
    assert pairs == {"a": "a5"} and excluded == {}


def test_a_bad_header_is_refused():
    with pytest.raises(MappingError):
        parse_file("user_id,other\na,a5\n")


def test_two_sources_onto_one_target_is_refused():
    with pytest.raises(MappingError):
        parse_file("source_user_id,target_user_id\na,shared\nc,shared\n")


def test_ids_that_collide_into_one_database_name_are_refused():
    # a-b and a_b are both valid ids but normalize to the same database name -- one tenant, refused.
    with pytest.raises(MappingError):
        parse_file("source_user_id,target_user_id\na-b,a5\na_b,a6\n")


def test_a_source_left_out_without_a_note_is_refused():
    with pytest.raises(MappingError):
        parse_file("source_user_id,target_user_id\na,\n")


def test_a_source_left_out_with_a_note_is_excluded():
    pairs, excluded = parse_file("source_user_id,target_user_id,note\na,,test data\n")
    assert pairs == {} and excluded == {"a": "test data"}


def test_source_for_target_finds_the_v04_side():
    from app.mapping import Mapping
    m = Mapping({"a": "a5", "c": "c5"}, "x")
    assert m.source_for_target("a5") == "a" and m.source_for_target("c5") == "c"
    assert m.source_for_target("zz") is None


def test_load_keeps_the_users_the_file_leaves_out(tmp_path):
    from app.mapping import HEADER_NOTE, load
    f = tmp_path / "m.csv"
    f.write_text(",".join(HEADER_NOTE) + "\na4,a5,\nkept4,,kept on v0.4 only\n", encoding="utf-8")
    m = load(f)
    assert m.pairs == {"a4": "a5"} and m.excluded == {"kept4": "kept on v0.4 only"}
