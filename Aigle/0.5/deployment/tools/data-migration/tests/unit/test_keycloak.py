"""Account rules against an in-memory realm; tests/integration/test_keycloak.py runs them on Keycloak."""
import io
import json

from app.keycloak import KeycloakMigration, comparable, load_export
from app.logs import Log
from app.mapping import Mapping
from app.subjects import Subjects

M = Mapping({"a": "a5", "b": "b5", "c": "c5", "d": "d5"}, "x")
S = Subjects(erased=frozenset({"c"}), restricted=frozenset({"d"}))


def _user(uid: str, **extra) -> dict:
    u = {"id": uid, "username": f"user-{uid}", "email": f"{uid}@x.invalid", "enabled": True,
         "attributes": {"gdpr_consent_memory": ["true"]}, "realmRoles": ["user"], "groups": [],
         "credentials": [{"type": "password", "createdDate": 1, "secretData": "{}", "credentialData": "{}"}]}
    u.update(extra)
    return u


class FakeRealm:
    def __init__(self, policy="ADMIN_EDIT", i18n=False, keeps_as=None):
        self.users: dict[str, dict] = {}
        self.policy, self.i18n, self.keeps_as = policy, i18n, keeps_as
        self.imported: list[dict] = []
        self.taken_ids: set[str] = set()                # ids another realm of the server already uses

    async def catalog(self):
        return {"user", "admin"}, {"raptor": {"reader"}}, {"/staff"}

    async def keeps(self):
        return {"username", "email", "firstName", "lastName"}, self.policy, self.i18n

    async def current(self, uid):
        return self.users.get(uid)

    async def find(self, **query):
        (key, value), = query.items()
        return [u for u in self.users.values() if u.get(key) == value]

    async def partial_import(self, users, if_exists="SKIP"):
        from app.keycloak import Duplicate
        if any(u["id"] in self.taken_ids for u in users):
            raise Duplicate("Duplicate resource error")
        for u in users:
            self.imported.append(u)
            kept = json.loads(json.dumps(u))
            if self.keeps_as:
                self.keeps_as(kept)
            if if_exists == "OVERWRITE":
                self.users[u["id"]] = kept
            else:
                self.users.setdefault(u["id"], kept)
        return {}


async def _run(users, realm, **kw):
    return await KeycloakMigration(users, realm, M, S, log=Log("r", stream=io.StringIO()), dry_run=False, **kw).run()


async def test_roles_groups_and_clients_the_target_lacks_are_dropped_never_created():
    realm = FakeRealm()
    r = await _run([_user("a", realmRoles=["user", "superuser"], groups=["/staff", "/vip"],
                          clientRoles={"raptor": ["reader", "writer"], "other": ["x"]})], realm)
    sent = realm.imported[0]
    assert sent["id"] == "a5" and sent["realmRoles"] == ["user"] and sent["groups"] == ["/staff"]
    assert sent["clientRoles"] == {"raptor": ["reader"]}
    assert sorted(r.dropped["a"]) == ["client:other/x", "group:/vip", "role:raptor/writer", "role:superuser"]


async def test_erased_restricted_unmapped_and_service_accounts_stay_out():
    realm = FakeRealm()
    r = await _run([_user("a"), _user("c"), _user("d"), _user("z"),
                    _user("svc", serviceAccountClientId="raptor")], realm)
    assert [u["id"] for u in realm.imported] == ["a5"]
    assert r.excluded == {"erased": 1, "restricted": 1, "service_account": 1} and r.stopped_users == ["z"]


async def test_consents_and_identity_provider_links_are_not_copied():
    realm = FakeRealm()
    await _run([_user("a", clientConsents=[{"clientId": "raptor"}], federatedIdentities=[{"userId": "g"}])], realm)
    assert "clientConsents" not in realm.imported[0] and "federatedIdentities" not in realm.imported[0]


async def test_nothing_is_imported_when_the_realm_would_drop_attributes():
    for realm, lost in ((FakeRealm(policy=None), "gdpr_consent_memory"),
                        (FakeRealm(), "locale")):
        r = await _run([_user("a", attributes={"gdpr_consent_memory": ["true"], "locale": ["en"]})], realm)
        assert r.status == "stopped" and lost in r.reason and realm.imported == []


async def test_a_named_attribute_may_be_dropped_and_is_reported():
    realm = FakeRealm()
    r = await _run([_user("a", attributes={"gdpr_consent_memory": ["true"], "locale": ["en"]})], realm,
                   drop_attributes={"locale"})
    assert r.status == "done" and realm.imported[0]["attributes"] == {"gdpr_consent_memory": ["true"]}
    assert r.dropped["a"] == ["attribute:locale"]
    assert (await _run([_user("a", attributes={"locale": ["en"]})], FakeRealm(i18n=True))).status == "done"


async def test_what_keycloak_kept_is_read_back_and_a_difference_reported():
    realm = FakeRealm(keeps_as=lambda u: u.update(email=u["email"].upper()))
    r = await _run([_user("a")], realm)
    assert len(r.conflicts) == 1 and "['email']" in r.conflicts[0]


async def test_existing_accounts_are_never_overwritten_and_a_rerun_skips():
    realm = FakeRealm()
    realm.users["other"] = {"id": "other", "username": "user-a"}
    r = await _run([_user("a")], realm)
    assert realm.imported == [] and "username" in r.conflicts[0]
    realm2 = FakeRealm()
    await _run([_user("a")], realm2)
    again = await _run([_user("a")], realm2)
    assert (again.migrated, again.unchanged, len(realm2.imported)) == (0, 1, 1)
    realm2.users["a5"]["enabled"] = False                       # changed on v0.5 since
    third = await _run([_user("a")], realm2)
    assert third.migrated == 0 and "differs" in third.conflicts[0]


def test_comparable_ignores_secrets_and_order(tmp_path):
    a = _user("a", realmRoles=["b", "a"], credentials=[{"type": "password", "createdDate": 1, "secretData": "s1"}])
    b = _user("a", realmRoles=["a", "b"], credentials=[{"type": "password", "createdDate": 1, "secretData": "s2"}])
    assert comparable(a) == comparable(b)
    f = tmp_path / "r-realm.json"
    f.write_text(json.dumps({"realm": "r", "users": [a]}))
    (tmp_path / "r-users-0.json").write_text(json.dumps({"realm": "r", "users": [b]}))
    (tmp_path / "other-users-0.json").write_text(json.dumps({"realm": "other", "users": [a]}))
    assert len(load_export(tmp_path, "r")) == 2 and len(load_export(f, "r")) == 1


def test_keycloak_mapping_drafts_an_identity_mapping_without_service_accounts(tmp_path, capsys):
    from app import __main__ as cli
    from app.mapping import parse
    (tmp_path / "r-realm.json").write_text(json.dumps({"realm": "r", "users": [
        _user("b"), _user("a"), _user("svc", serviceAccountClientId="raptor")]}))
    assert cli.main(["keycloak-mapping", str(tmp_path), "--realm", "r"]) == 0
    assert parse(capsys.readouterr().out) == {"a": "a", "b": "b"}


async def test_an_id_taken_elsewhere_on_the_server_fails_only_that_account():
    realm = FakeRealm()
    realm.taken_ids = {"b5"}
    r = await _run([_user("a"), _user("b")], realm)
    assert r.status == "done" and [u["id"] for u in realm.imported] == ["a5"]
    assert r.migrated == 1 and len(r.conflicts) == 1 and "duplicate" in r.conflicts[0]
    assert "b5" not in r.planned


async def test_a_pilot_is_not_stopped_by_the_attributes_of_users_outside_its_mapping():
    realm = FakeRealm(policy=None)                       # would drop gdpr_consent_memory
    r = await KeycloakMigration([_user("a", attributes={}), _user("b")], realm, M.restrict(["a"]), S,
                                log=Log("r", stream=io.StringIO()), dry_run=False, only={"a"}).run()
    assert r.status == "done" and [u["id"] for u in realm.imported] == ["a5"]


async def test_the_attribute_check_covers_only_the_users_of_the_run_whatever_the_mapping():
    realm = FakeRealm(policy=None)                       # would drop gdpr_consent_memory
    r = await _run([_user("a", attributes={}), _user("b")], realm, only={"a"})
    assert r.status == "done" and [u["id"] for u in realm.imported] == ["a5"]
    with_b = await _run([_user("a", attributes={}), _user("b")], FakeRealm(policy=None), only={"b"})
    assert with_b.status == "stopped" and "gdpr_consent_memory" in with_b.reason


class ReadRealm(FakeRealm):
    async def get(self, path):
        return self.users.get(path.rsplit("/", 1)[1])


async def test_reconcile_flags_a_restricted_account_copied_to_the_target():
    from app.keycloak import reconcile
    d = _user("d", createdTimestamp=5)
    realm = ReadRealm()
    plan = await KeycloakMigration([d], realm, M, S, log=Log("r", stream=io.StringIO()), dry_run=True,
                                   compare_target=False).run()
    assert (await reconcile(realm, plan, S, [d], M))["match"]
    realm.users["d5"] = dict(d, id="d5")                # copied although processing is restricted
    entry = await reconcile(realm, plan, S, [d], M)
    assert not entry["match"] and len(entry["restricted_present_in_target"]) == 1
    realm.users["d5"] = dict(d, id="d5", createdTimestamp=9)   # an account v0.5 already had: not a copy
    assert (await reconcile(realm, plan, S, [d], M))["match"]
    realm.users["d5"] = dict(d, id="d5")
    pilot = await reconcile(realm, plan, S, [d], M.restrict(["a"]))   # a pilot's reconcile still checks everyone
    assert not pilot["match"] and len(pilot["restricted_present_in_target"]) == 1


async def test_reconcile_finds_an_erased_account_copied_under_its_mapped_id():
    from app.keycloak import reconcile
    c = _user("c", createdTimestamp=5)
    realm = ReadRealm()
    plan = await KeycloakMigration([c], realm, M, S, log=Log("r", stream=io.StringIO()), dry_run=True,
                                   compare_target=False).run()
    realm.users["c5"] = dict(c, id="c5")                # mapping c -> c5 is not the identity
    entry = await reconcile(realm, plan, S, [c], M)
    assert not entry["match"] and len(entry["erased_present_in_target"]) == 1


async def test_reconcile_never_passes_a_plan_that_did_not_finish():
    from app.keycloak import reconcile
    b = _user("b")                                       # consent attributes, but the realm would drop them
    realm = ReadRealm(policy=None)                       # so the plan stops before planning anyone
    plan = await KeycloakMigration([b], realm, M, S, log=Log("r", stream=io.StringIO()), dry_run=True,
                                   compare_target=False).run()
    assert plan.status == "stopped" and plan.planned == {}
    entry = await reconcile(realm, plan, S, [b], M)
    assert not entry["match"] and entry["plan_incomplete"]


async def test_reconcile_passes_when_every_user_is_left_out_on_purpose():
    from app.keycloak import reconcile
    c = _user("c", createdTimestamp=5)                   # erased: never migrated
    realm = ReadRealm()
    plan = await KeycloakMigration([c], realm, M, S, log=Log("r", stream=io.StringIO()), dry_run=True,
                                   compare_target=False).run()
    assert plan.planned == {}
    entry = await reconcile(realm, plan, S, [c], M)
    assert entry["match"] and not entry["plan_incomplete"]


# ── --keycloak-overwrite-existing (v0.4's account wins) ──────────────────────────────

def _seeded(realm, uid="a5", **extra):
    """An account the v0.5 realm import created with the same id and username as v0.4's, but an older password."""
    realm.users[uid] = {"id": uid, "username": "user-a", "email": "a@x.invalid", "enabled": True,
                        "attributes": {}, "realmRoles": ["user"], "groups": [],
                        "credentials": [{"type": "password", "createdDate": 0}], **extra}


async def test_without_the_flag_a_seeded_account_is_a_conflict_and_kept():
    realm = FakeRealm()
    _seeded(realm)
    r = await _run([_user("a", username="user-a", email="a@x.invalid")], realm)
    assert realm.imported == [] and r.overwritten == 0 and "differs" in r.conflicts[0]
    assert realm.users["a5"]["credentials"][0]["createdDate"] == 0


async def test_with_the_flag_the_same_account_takes_v04s_password_and_attributes():
    realm = FakeRealm()
    _seeded(realm)
    r = await _run([_user("a", username="user-a", email="a@x.invalid")], realm, overwrite_existing=True)
    assert (r.migrated, r.overwritten, r.conflicts) == (0, 1, [])
    kept = realm.users["a5"]
    assert kept["credentials"][0]["createdDate"] == 1                       # v0.4's credential
    assert kept["attributes"] == {"gdpr_consent_memory": ["true"]}            # and its consent
    again = await _run([_user("a", username="user-a", email="a@x.invalid")], realm, overwrite_existing=True)
    assert (again.overwritten, again.unchanged) == (0, 1)                    # a re-run changes nothing


async def test_the_flag_never_replaces_a_different_account():
    realm = FakeRealm()
    _seeded(realm)
    realm.users["a5"]["username"] = "someone-else"                           # same id, another account
    r = await _run([_user("a", username="user-a", email="a@x.invalid")], realm, overwrite_existing=True)
    assert r.overwritten == 0 and realm.imported == [] and "differs" in r.conflicts[0]


async def test_a_dry_run_counts_what_would_be_overwritten_and_writes_nothing():
    realm = FakeRealm()
    _seeded(realm)
    r = await KeycloakMigration([_user("a", username="user-a", email="a@x.invalid")], realm, M, S,
                                log=Log("r", stream=io.StringIO()), dry_run=True, overwrite_existing=True).run()
    assert r.overwritten == 1 and realm.imported == []


async def test_an_account_left_out_by_decision_is_counted_not_stopped():
    m = Mapping({"a": "a5"}, "x", excluded={"b": "deleted account"})
    r = await KeycloakMigration([_user("a"), _user("b")], FakeRealm(), m, S, log=Log("r", stream=io.StringIO()),
                                dry_run=True).run()
    assert (r.migrated, r.excluded, r.stopped_users) == (1, {"by_decision": 1}, [])
