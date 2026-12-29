from app.mapping import Mapping, db_name_for
from app.subjects import Subjects, decide

M = Mapping({"a": "a5", "c": "c5", "d": "d5"}, "x")
S = Subjects(erased=frozenset({"c"}), restricted=frozenset({"d"}))


def test_a_mapped_user_migrates():
    assert decide("a", M, S).action == "migrate" and decide("a", M, S).target == "a5"


def test_an_erased_user_is_prohibited_even_when_mapped():
    assert decide("c", M, S).action == "prohibited"


def test_a_restricted_user_is_blocked_unless_allowed():
    assert decide("d", M, S).action == "blocked"
    assert decide("d", M, S, allow_restricted=True).action == "migrate"


def test_an_unmapped_user_is_unresolved():
    assert decide("z", M, S).action == "unresolved"


def test_erased_database_names():
    assert S.erased_db_names() == {db_name_for("c"): "c"}


def test_a_user_left_out_by_decision_is_excluded_with_its_note():
    m = Mapping({"a": "a5"}, "x", excluded={"t": "test data"})
    d = decide("t", m, Subjects(erased=frozenset(), restricted=frozenset()))
    assert (d.action, d.target, d.reason) == ("excluded", None, "left out by decision: test data")


def test_erasure_still_wins_over_a_decision():
    m = Mapping({}, "x", excluded={"c": "test data"})
    assert decide("c", m, S).action == "prohibited"
