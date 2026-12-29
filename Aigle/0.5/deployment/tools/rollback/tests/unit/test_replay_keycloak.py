import asyncio

from app.mapping import Mapping
from app.replay_keycloak import ReplayKeycloak, _Stop
from app.subjects import Subjects

# pairs are v0.4 -> v0.5; "a5" reverses to "a", so a user with that id is in the moving set.
M = Mapping({"a": "a5"}, "x")
S = Subjects(erased=frozenset({"c5"}), restricted=frozenset())


class _Realm:
    def __init__(self, keeps_result):
        self._keeps = keeps_result

    async def keeps(self):
        return self._keeps


def test_check_attributes_stops_when_the_realm_would_drop_a_consent_attribute():
    users = [{"id": "a5", "username": "u", "attributes": {"gdpr_consent_x": ["1"]}}]
    m = ReplayKeycloak(users, _Realm((set(), None, False)), M, S, dry_run=True)
    try:
        asyncio.run(m._check_attributes())
        raise AssertionError("expected _Stop")
    except _Stop as exc:
        assert "gdpr_consent_x" in str(exc) and "ADMIN_EDIT" in str(exc)


def test_check_attributes_passes_when_the_policy_keeps_unmanaged_attributes():
    users = [{"id": "a5", "username": "u", "attributes": {"gdpr_consent_x": ["1"], "locale": ["en"]}}]
    m = ReplayKeycloak(users, _Realm(({"gdpr_consent_x", "locale"}, "ENABLED", True)), M, S, dry_run=True)
    asyncio.run(m._check_attributes())   # must not raise


def test_check_attributes_ignores_users_the_replay_would_not_move():
    # an erased user's attributes are not "moving" -- their absence from the profile is no loss
    users = [{"id": "c5", "username": "u", "attributes": {"gdpr_consent_x": ["1"]}}]
    m = ReplayKeycloak(users, _Realm((set(), None, False)), M, S, dry_run=True)
    asyncio.run(m._check_attributes())   # must not raise


def test_partial_import_distinguishes_a_conflict_from_a_server_error():
    import asyncio

    from app.replay_keycloak import Duplicate, Realm

    class _Resp:
        def __init__(self, code, body=None):
            self.status_code = code
            self.text = "x"
            self._body = body or {}

        def json(self):
            return self._body

    class _Http:
        def __init__(self, code):
            self.code = code

        async def post(self, url, **kw):
            if "token" in url:
                return _Resp(200, {"access_token": "t"})
            return _Resp(self.code)

        async def aclose(self):
            pass

    def _run(code):
        realm = Realm("http://x:1", "r", "u", "p")
        realm._http = _Http(code)
        try:
            asyncio.run(realm.partial_import([{"id": "u"}]))
        except Exception as exc:                       # noqa: BLE001
            return exc
        return None

    assert isinstance(_run(409), Duplicate)
    err = _run(500)
    # a 500 is a server error, never a conflict -- it must not send the operator
    # hunting for taken usernames (or trigger the per-user retry)
    assert isinstance(err, RuntimeError) and not isinstance(err, Duplicate)


def test_comparable_sorts_credentials_with_and_without_a_created_date():
    from app.replay_keycloak import comparable
    user = {"id": "u", "credentials": [{"type": "password"}, {"type": "totp", "createdDate": 123}]}
    c = comparable(user)     # must not raise: a None createdDate sorts beside an int
    assert len(c["credentials"]) == 2


def test_comparable_normalizes_group_references_to_the_name():
    # an export lists a user's groups by name, the Admin API by path -- both compare equal
    from app.replay_keycloak import comparable
    by_name = {"groups": ["staff", "managers"]}
    by_path = {"groups": ["/staff", "/staff/managers"]}
    assert comparable(by_name)["groups"] == comparable(by_path)["groups"] == ["managers", "staff"]


def test_catalog_keeps_group_names_and_paths():
    from app.replay_keycloak import Realm

    class _FakeGet(Realm):
        def __init__(self):
            pass

        async def get(self, path, **kw):
            if path == "/roles":
                return [{"name": "user"}]
            if path == "/clients":
                return []
            if path == "/groups":
                return [{"id": "g1", "name": "staff", "path": "/staff", "subGroups": [
                    {"id": "g2", "name": "managers", "path": "/staff/managers"}]}]
            return []

    _, _, groups = asyncio.run(_FakeGet().catalog())
    assert {"staff", "/staff", "managers", "/staff/managers"} <= groups


def test_prepare_keeps_export_groups_the_realm_defines_by_either_form():
    users = [{"id": "a5", "username": "u", "groups": ["staff"]}]
    m = ReplayKeycloak(users, _Realm((set(), None, False)), M, S, dry_run=True)
    out = m._prepare(users[0], ({"user"}, {}, {"staff", "/staff", "managers", "/staff/managers"}))
    assert out["groups"] == ["staff"] and not m.result.dropped


def test_partial_import_refreshes_an_expired_admin_token_once():
    # regression: only get() refreshed on 401, so a replay longer than the token's 60 s life
    # failed midway with some accounts imported and the rest missing
    import asyncio

    from app.replay_keycloak import Realm

    class _Resp:
        def __init__(self, code, body=None):
            self.status_code, self.text, self._body = code, "x", body or {}

        def json(self):
            return self._body

    class _Http:
        def __init__(self):
            self.tokens, self.imports = 0, []

        async def post(self, url, headers=None, **kw):
            if "token" in url:
                self.tokens += 1
                return _Resp(200, {"access_token": f"t{self.tokens}"})
            self.imports.append(headers["Authorization"])
            return _Resp(401 if headers["Authorization"] == "Bearer t1" else 200, {"added": 1})

    realm = Realm("http://x:1", "r", "u", "p")
    realm._http = http = _Http()
    assert asyncio.run(realm.partial_import([{"id": "u"}])) == {"added": 1}
    assert http.imports == ["Bearer t1", "Bearer t2"] and http.tokens == 2


class _FullRealm:
    """A v0.4 realm holding one account per id; partialImport records the policy it was given."""

    def __init__(self, accounts):
        self.accounts, self.imports = dict(accounts), []

    async def catalog(self):
        return None, {}, set()

    async def keeps(self):
        return set(), "ADMIN_EDIT", True

    async def current(self, uid):
        return self.accounts.get(uid)

    async def list_accounts(self):
        return list(self.accounts.values())

    async def find(self, **kw):
        return [a for a in self.accounts.values() if any(a.get(k) == v for k, v in kw.items())]

    async def partial_import(self, users, policy="SKIP"):
        self.imports.append((policy, [u["id"] for u in users]))
        for u in users:
            if policy == "OVERWRITE" or u["id"] not in self.accounts:
                self.accounts[u["id"]] = u          # recreated from the representation alone

    async def links(self, uid):
        a = self.accounts.get(uid) or {}
        return list(a.get("federatedIdentities") or []), list(a.get("clientConsents") or [])


def test_an_account_changed_on_v05_overwrites_its_v04_self():
    # regression: a new password / consent stamp / email made the same person a conflict, the
    # leg failed and a re-run changed nothing
    import asyncio

    from app.mapping import Mapping
    old = {"id": "u1", "username": "amy", "email": "a@x", "credentials": [{"type": "password", "createdDate": 1}]}
    new = {**old, "credentials": [{"type": "password", "createdDate": 2}]}
    realm = _FullRealm({"u1": old})
    m = ReplayKeycloak([new], realm, Mapping({"u1": "u1"}, "x"), S, dry_run=False)
    r = asyncio.run(m.run())
    assert r.status == "done" and r.overwritten == 1 and not r.conflicts and not r.readback
    assert realm.imports == [("OVERWRITE", ["u1"])]


def test_a_re_run_keeps_a_v04_account_disabled():
    # regression: the export's enabled=True overwrote an account the privacy owner had disabled
    import asyncio

    from app.mapping import Mapping
    old = {"id": "u1", "username": "amy", "email": "a@x", "enabled": False}
    realm = _FullRealm({"u1": old})
    m = ReplayKeycloak([{**old, "enabled": True, "firstName": "Amy"}], realm, Mapping({"u1": "u1"}, "x"), S,
                       dry_run=False)
    r = asyncio.run(m.run())
    assert realm.accounts["u1"]["enabled"] is False and r.kept_disabled == ["u1"]
    assert realm.accounts["u1"]["firstName"] == "Amy"          # the other v0.5 changes still land


def test_a_remapped_account_is_written_back_under_its_v04_id():
    # regression: replayed under its v0.5 id, while every other leg reverses the data under the v0.4 id
    import asyncio

    from app.mapping import Mapping
    realm = _FullRealm({"u4": {"id": "u4", "username": "bob", "email": "b@x"}})
    m = ReplayKeycloak([{"id": "u5", "username": "bob", "email": "b2@x"}], realm,
                       Mapping({"u4": "u5"}, "x"), S, dry_run=False)
    r = asyncio.run(m.run())
    assert r.overwritten == 1 and not r.conflicts and set(realm.accounts) == {"u4"}
    assert realm.accounts["u4"]["email"] == "b2@x"


def test_a_username_another_v04_account_holds_is_a_conflict():
    import asyncio

    from app.mapping import Mapping
    realm = _FullRealm({"other": {"id": "other", "username": "carol"}})
    m = ReplayKeycloak([{"id": "u5", "username": "carol"}], realm, Mapping({"u4": "u5"}, "x"), S, dry_run=False)
    r = asyncio.run(m.run())
    assert r.conflicts and realm.imports == []


def test_an_overwrite_carries_v04s_identity_provider_links():
    # regression: OVERWRITE recreated the account without its IdP link and consents
    import asyncio

    from app.mapping import Mapping
    fed = [{"identityProvider": "google", "userId": "g1", "userName": "amy"}]
    old = {"id": "u1", "username": "amy", "email": "a@x", "federatedIdentities": fed,
           "clientConsents": [{"clientId": "app", "grantedClientScopes": ["email"]}]}
    new = {"id": "u1", "username": "amy", "email": "new@x"}
    realm = _FullRealm({"u1": old})
    r = asyncio.run(ReplayKeycloak([new], realm, Mapping({"u1": "u1"}, "x"), S, dry_run=False).run())
    assert r.overwritten == 1 and not r.readback
    assert realm.accounts["u1"]["federatedIdentities"] == fed
    assert realm.accounts["u1"]["clientConsents"][0]["clientId"] == "app"


def test_erased_awaiting_and_restricted_users_are_left_disabled_and_logged_out_on_v04():
    # v0.4 has no erased / restricted state: the account is kept but cannot sign in
    import asyncio

    from app.mapping import Mapping
    from app.subjects import Subjects

    class _Realm(_FullRealm):
        def __init__(self, accounts):
            super().__init__(accounts)
            self.logged_out = []

        async def disable(self, uid):
            self.accounts[uid] = {**self.accounts[uid], "enabled": False}

        async def logout(self, uid):
            self.logged_out.append(uid)

    def acct(uid):
        return {"id": uid, "username": uid, "email": f"{uid}@x", "enabled": True}
    subj = Subjects(erased=frozenset({"e5"}), restricted=frozenset({"r5"}), awaiting={"w5": "deferred"})
    m_ = Mapping({"a": "a5", "e": "e5", "r": "r5", "w": "w5"}, "x")
    realm = _Realm({"e": acct("e"), "r": acct("r")})
    export = [acct("a5"), acct("w5"), acct("r5")]
    r = asyncio.run(ReplayKeycloak(export, realm, m_, subj, dry_run=False).run())
    assert r.status == "done" and not r.disable_failed
    assert sorted(r.disabled) == [("e", "erased_on_v05"), ("r", "restricted"), ("w", "erasure_deferred")]
    # absent on v0.5 however it went: kept, disabled; a service account never is
    r2 = _Realm({"a": acct("a"), "gone": acct("gone"),
                 "svc": {**acct("svc"), "serviceAccountClientId": "raptor"}})
    res = asyncio.run(ReplayKeycloak([acct("a5")], r2, Mapping({"a": "a5"}, "x"), subj, dry_run=False).run())
    assert res.disabled == [("gone", "absent_on_v05")] and r2.accounts["gone"]["enabled"] is False
    assert r2.accounts["svc"]["enabled"] is True and r2.accounts["a"]["enabled"] is True
    # one the mapping deliberately left out: disabled too, its reason and note kept apart
    r3 = _Realm({"a": acct("a"), "kept": acct("kept")})
    res = asyncio.run(ReplayKeycloak([acct("a5")], r3, Mapping({"a": "a5"}, "x", {"kept": "test\taccount"}),
                                     subj, dry_run=False).run())
    assert res.disabled == [("kept", "not_migrated: test account")] and r3.accounts["kept"]["enabled"] is False
    assert realm.accounts["w"]["enabled"] is False      # imported already disabled
    assert realm.accounts["a"].get("enabled", True) is True
    assert sorted(realm.logged_out) == ["e", "r", "w"]
    # a dry run only counts
    realm = _Realm({"e": acct("e")})
    r = asyncio.run(ReplayKeycloak([], realm, Mapping({"e": "e5"}, "x"), subj, dry_run=True).run())
    assert r.disabled == [("e", "erased_on_v05")] and realm.accounts["e"]["enabled"] is True


def test_a_disabled_owners_mcp_clients_are_disabled_too():
    # an MCP agent signs in as its Keycloak client, so disabling its owner alone leaves it working
    import asyncio

    from app.mapping import Mapping
    from app.subjects import Subjects

    class _Realm(_FullRealm):
        def __init__(self, accounts, clients):
            super().__init__(accounts)
            self.clients = clients

        async def disable(self, uid):
            self.accounts[uid] = {**self.accounts[uid], "enabled": False}

        async def logout(self, uid):
            pass

        async def client(self, cid):
            return self.clients.get(cid)

        async def disable_client(self, cid):
            self.clients[cid] = {**self.clients[cid], "enabled": False}

    def acct(uid):
        return {"id": uid, "username": uid, "email": f"{uid}@x", "enabled": True}

    def mk():
        return _Realm({"a": acct("a"), "gone": acct("gone")},
                      {"agent-gone": {"id": "1", "enabled": True}, "agent-a": {"id": "2", "enabled": True}})
    owners = {"agent-gone": "gone", "agent-a": "a", "agent-deleted": "gone"}
    realm = mk()
    r = asyncio.run(ReplayKeycloak([acct("a5")], realm, Mapping({"a": "a5"}, "x"), Subjects(),
                                   dry_run=False, mcp_owners=owners).run())
    assert r.clients_disabled == [("agent-gone", "gone")] and not r.disable_failed
    assert realm.clients["agent-gone"]["enabled"] is False and realm.clients["agent-a"]["enabled"] is True
    realm = mk()
    r = asyncio.run(ReplayKeycloak([acct("a5")], realm, Mapping({"a": "a5"}, "x"), Subjects(),
                                   dry_run=True, mcp_owners=owners).run())
    assert r.clients_disabled == [("agent-gone", "gone")] and realm.clients["agent-gone"]["enabled"] is True
    # no registry given: said so, not silently clean
    r = asyncio.run(ReplayKeycloak([acct("a5")], mk(), Mapping({"a": "a5"}, "x"), Subjects(), dry_run=True).run())
    assert r.as_dict()["mcp_clients_disabled"].startswith("not checked")


def test_mcp_agent_owners_reads_the_registry_and_skips_unknown_registrants(monkeypatch):
    import asyncio

    from app import legs

    class _Redis:
        async def scan_iter(self, match, count):
            for k in ("mcp:agent-owner:c1", "mcp:agent-owner:c2"):
                yield k

        async def mget(self, keys):
            return ["u1", "unknown"]

        async def aclose(self):
            pass

    monkeypatch.setattr(legs, "_redis", lambda url: _Redis())
    assert asyncio.run(legs.mcp_agent_owners("redis://x/3")) == {"c1": "u1"}


def test_an_overwrite_that_loses_an_idp_link_or_consent_is_a_failure():
    # regression: the lost link went to readback only and the run still passed
    import asyncio

    from app.mapping import Mapping
    fed = [{"identityProvider": "google", "userId": "g1", "userName": "amy"}]
    old = {"id": "u1", "username": "amy", "email": "a@x", "federatedIdentities": fed,
           "clientConsents": [{"clientId": "app"}]}

    class _Lossy(_FullRealm):
        async def partial_import(self, users, policy="SKIP"):
            await super().partial_import([{k: v for k, v in u.items()
                                           if k not in ("federatedIdentities", "clientConsents")} for u in users],
                                         policy)

    realm = _Lossy({"u1": old})
    r = asyncio.run(ReplayKeycloak([{"id": "u1", "username": "amy", "email": "new@x"}], realm,
                                   Mapping({"u1": "u1"}, "x"), S, dry_run=False).run())
    assert len(r.links_lost) == 2 and "google" in r.links_lost[0] and "app" in r.links_lost[1]


def test_accounts_are_disabled_even_when_the_import_fails_and_one_disable_is_refused():
    # regression: an import error skipped every disable; one refused disable stopped the rest
    import asyncio

    from app.mapping import Mapping
    from app.subjects import Subjects

    class _Realm(_FullRealm):
        async def partial_import(self, users, policy="SKIP"):
            raise RuntimeError("HTTP 500")

        async def disable(self, uid):
            if uid == "e1":
                raise RuntimeError("HTTP 403")
            self.accounts[uid] = {**self.accounts[uid], "enabled": False}

        async def logout(self, uid):
            pass

    def acct(uid):
        return {"id": uid, "username": uid, "enabled": True}
    realm = _Realm({"e1": acct("e1"), "e2": acct("e2"), "n": acct("n")})
    subj = Subjects(erased=frozenset({"e1", "e2"}))
    r = asyncio.run(ReplayKeycloak([acct("n5")], realm, Mapping({"e1": "e1", "e2": "e2", "n": "n5"}, "x"),
                                   subj, dry_run=False).run())
    assert r.status == "failed"
    assert realm.accounts["e2"]["enabled"] is False and r.disable_failed == ["e1"]


def test_an_unreadable_mcp_registry_still_disables_accounts_and_fails_the_leg(monkeypatch, tmp_path):
    # regression: a Redis error raised out of the leg before any account was disabled
    import asyncio
    from types import SimpleNamespace

    from app import legs, replay_keycloak
    from app.mapping import Mapping
    from app.subjects import Subjects
    ran = []

    async def owners(url):
        raise ConnectionError("redis down")

    class _Realm:
        def __init__(self, *a, **k):
            pass

        async def close(self):
            pass

    class _Replay:
        def __init__(self, *a, mcp_owners=None, **k):
            ran.append(mcp_owners)

        async def run(self):
            return replay_keycloak.ReplayResult(status="done")

    monkeypatch.setattr(legs, "mcp_agent_owners", owners)
    monkeypatch.setattr(replay_keycloak, "load_export", lambda p, realm: [{"id": "u5"}])
    monkeypatch.setattr(replay_keycloak, "Realm", _Realm)
    monkeypatch.setattr(replay_keycloak, "ReplayKeycloak", _Replay)
    kc = SimpleNamespace(url="u", realm="r", admin_user="a", admin_password="p", admin_realm="master",
                         admin_client="admin-cli")
    settings = SimpleNamespace(dst_keycloak=kc, dst_mcp_redis_url="redis://x/3", http_timeout=1.0)
    args = SimpleNamespace(keycloak_export=str(tmp_path), dry_run=False, allow_restricted=False)
    _out, check = asyncio.run(legs.keycloak(args, settings, Mapping({}, "x"), Subjects()))
    assert ran == [None]                     # the replay (and its disable step) still ran
    assert not check.passed and "not disabled" in check.detail


def test_a_dry_run_with_conflicts_fails_its_check(monkeypatch, tmp_path):
    # regression: the dry run dropped the conflicts and exited 0; the real run then failed on them
    import asyncio
    from types import SimpleNamespace

    from app import legs, replay_keycloak
    from app.mapping import Mapping
    from app.subjects import Subjects

    class _Realm:
        def __init__(self, *a, **k):
            pass

        async def close(self):
            pass

    class _Replay:
        def __init__(self, *a, **k):
            pass

        async def run(self):
            return replay_keycloak.ReplayResult(status="dry_run", conflicts=[{"user": "u5"}])

    monkeypatch.setattr(replay_keycloak, "load_export", lambda p, realm: [{"id": "u5"}])
    monkeypatch.setattr(replay_keycloak, "Realm", _Realm)
    monkeypatch.setattr(replay_keycloak, "ReplayKeycloak", _Replay)
    kc = SimpleNamespace(url="u", realm="r", admin_user="a", admin_password="p", admin_realm="master",
                         admin_client="admin-cli")
    settings = SimpleNamespace(dst_keycloak=kc, dst_mcp_redis_url=None, http_timeout=1.0)
    args = SimpleNamespace(keycloak_export=str(tmp_path), dry_run=True, allow_restricted=False)
    _out, check = asyncio.run(legs.keycloak(args, settings, Mapping({}, "x"), Subjects()))
    assert check.configured and not check.passed and "conflict" in check.detail


def test_an_unreadable_export_names_the_cause_not_zero_users(tmp_path):
    # regression: glob() on a directory it cannot list returned nothing -> "loaded 0 users"
    import asyncio
    import os
    from types import SimpleNamespace

    from app import legs
    from app.mapping import Mapping
    from app.subjects import Subjects
    if os.geteuid() == 0:
        import pytest
        pytest.skip("root reads a 000 directory")
    d = tmp_path / "kc"
    d.mkdir(mode=0o000)
    try:
        settings = SimpleNamespace(dst_keycloak=SimpleNamespace(realm="r"))
        args = SimpleNamespace(keycloak_export=str(d), dry_run=True, allow_restricted=False)
        out, check = asyncio.run(legs.keycloak(args, settings, Mapping({}, "x"), Subjects()))
    finally:
        d.chmod(0o700)
    assert out["status"] == "failed" and "cannot read the export" in out["reason"] and not check.passed
