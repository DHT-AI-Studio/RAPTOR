from app.mapping import Mapping
from app.rules import decide
from app.subjects import Subjects

# pairs are v0.4 -> v0.5; rollback's decide takes a v0.5 user and maps it back to the v0.4 user.
M = Mapping({"a": "a5", "c": "c5", "d": "d5"}, "x")
S = Subjects(erased=frozenset({"c5"}), restricted=frozenset({"d5"}))


def test_a_mapped_v05_user_reverses_to_its_v04_user():
    d = decide("a5", M, S)
    assert d.action == "reverse" and d.target == "a"


def test_an_erased_user_is_prohibited_even_when_mapped():
    assert decide("c5", M, S).action == "prohibited"


def test_a_restricted_user_is_blocked_unless_allowed():
    d = decide("d5", M, S)
    assert d.action == "blocked" and d.target == "d"
    assert decide("d5", M, S, allow_restricted=True).action == "reverse"


def test_an_unmapped_v05_user_is_unresolved():
    assert decide("z5", M, S).action == "unresolved"


def test_erasure_wins_over_everything():
    # an erased user with no v0.4 counterpart is still prohibited, not unresolved
    assert decide("ghost5", Mapping({}, "x"), Subjects(erased=frozenset({"ghost5"}))).action == "prohibited"


def test_a_restricted_user_with_no_v04_counterpart_is_unresolved():
    # the mapping check runs before the restriction check: there is nothing to roll back anyway
    s = Subjects(erased=frozenset(), restricted=frozenset({"ghost5"}))
    assert decide("ghost5", M, s).action == "unresolved"


def test_erasure_wins_over_restriction():
    both = Subjects(erased=frozenset({"c5"}), restricted=frozenset({"c5"}))
    assert decide("c5", M, both).action == "prohibited"


def test_only_erasing_states_count_as_erased():
    # pending_confirmation / expired never erased anything; deferred is a legal hold that
    # requires the data be kept
    from app.subjects import ERASING_STATES
    assert set(ERASING_STATES) == {"pending", "in_progress", "completed", "partial_failure", "already_erased"}
    assert not {"deferred", "pending_confirmation", "expired"} & set(ERASING_STATES)


def test_erasure_reruns_list_the_v04_ids_of_v05_erased_users():
    from app.mapping import Mapping
    from app.rules import erasure_reruns
    from app.subjects import Subjects
    m = Mapping({"a": "a5", "b": "b5"}, "x")
    s = Subjects(erased=frozenset({"a5", "old4"}), restricted=frozenset())
    assert erasure_reruns(m, s) == ["a"]       # old4 was erased on v0.4 already: nothing to re-run


def test_deferred_and_unconfirmed_erasures_are_listed_for_v04():
    # regression: neither erased nor listed, the job row held back -- the request was lost
    from app.rules import awaiting_erasures
    m = Mapping({"a": "a5", "b": "b5"}, "x")
    s = Subjects(awaiting={"a5": "deferred", "b5": "pending_confirmation", "z5": "deferred"})
    assert awaiting_erasures(m, s) == [("a", "deferred"), ("b", "pending_confirmation")]


def test_consent_withdrawals_list_the_v04_stores_to_clear():
    # regression: a withdrawn purpose's pre-cutover copy stayed on v0.4 and nothing listed it
    from app.rules import consent_withdrawals
    m = Mapping({"a": "a5"}, "x")
    s = Subjects(withdrawn={"a5": frozenset({"module_25", "module_34"}), "z5": frozenset({"module_26"})})
    assert consent_withdrawals(m, s) == [("a", "module_25")]     # 34 has no v0.4 store


def test_id_files_are_0600_from_creation(tmp_path):
    import stat

    from rollback import _write_ids
    p = tmp_path / "x.txt"
    _write_ids(p, ["a", "b"])
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and p.read_text() == "a\nb\n"


def test_an_unfinished_withdrawal_is_not_counted_as_cleared():
    # regression: a pending / partial_failure withdrawal still has the data on v0.5
    from app.subjects import split_withdrawals
    rows = [{"user_id": "a5", "status": "completed", "store_statuses": '{"module_26": "deleted"}'},
            {"user_id": "b5", "status": "partial_failure", "store_statuses": {"module_26": "failed"}},
            {"user_id": "c5", "status": "in_progress", "store_statuses": {"module_25": "in_progress"}}]
    done, open_ = split_withdrawals(rows, frozenset())
    assert done == {"a5": frozenset({"module_26"})}
    assert set(open_) == {"b5", "c5"}


def test_holds_and_restrictions_are_listed_for_v04():
    # regression: neither reaches v0.4, and nothing told the operator
    from app.rules import holds_and_restrictions
    m = Mapping({"a": "a5", "b": "b5"}, "x")
    s = Subjects(restricted=frozenset({"b5"}), held=frozenset({"a5", "z5"}))
    assert holds_and_restrictions(m, s) == [("a", "hold"), ("b", "restricted")]


def test_only_a_copied_store_of_a_reversed_user_is_held_back():
    from app.rules import held_back_withdrawals
    m = Mapping({"a": "a5", "b": "b5", "c": "c5"}, "x")
    s = Subjects(restricted=frozenset({"c5"}),
                 unfinished={"a5": frozenset({"module_34"}), "b5": frozenset({"module_26"}),
                             "c5": frozenset({"module_26"})})
    assert held_back_withdrawals(m, s, allow_restricted=False) == [("b", "module_26")]


def test_the_newest_withdrawal_per_store_decides_and_a_full_retry_skip_is_not_done():
    # regression: an old failed row stayed open after a later completed one; and the full-erasure
    # retry marks 22/25/26 skipped without deleting anything
    from app.subjects import split_withdrawals
    rows = [{"user_id": "a5", "status": "partial_failure", "store_statuses": {"module_26": "failed"}},
            {"user_id": "a5", "status": "completed", "store_statuses": {"module_26": "deleted"}},
            {"user_id": "b5", "status": "completed", "store_statuses": {"module_22": "skipped"}},
            {"user_id": "c5", "status": "completed", "store_statuses": {"module_34": "skipped"}}]
    done, open_ = split_withdrawals(rows, frozenset())
    assert done == {"a5": frozenset({"module_26"}), "c5": frozenset({"module_34"})}
    assert open_ == {"b5": frozenset({"module_22"})}


def test_an_unfinished_withdrawal_of_a_user_not_reversed_is_still_listed():
    # regression: a restricted user's unfinished withdrawal was on no list
    from app.rules import consent_withdrawals
    m = Mapping({"c": "c5"}, "x")
    s = Subjects(restricted=frozenset({"c5"}), unfinished={"c5": frozenset({"module_26"})})
    assert consent_withdrawals(m, s) == [("c", "module_26")]


def test_an_art21_objection_is_listed_with_holds_and_restrictions():
    # regression: an objection stops processing without a withdrawal job, so no list named it
    from app.rules import holds_and_restrictions
    m = Mapping({"a": "a5"}, "x")
    s = Subjects(objections=frozenset({("a5", "face_detection")}))
    assert holds_and_restrictions(m, s) == [("a", "objection:face_detection")]


def test_a_ccpa_opt_out_is_listed_with_holds_and_restrictions():
    from app.rules import holds_and_restrictions
    m = Mapping({"a": "a5"}, "x")
    assert holds_and_restrictions(m, Subjects(ccpa=frozenset({("a5", "limit_sensitive")}))) == \
        [("a", "ccpa:limit_sensitive")]
