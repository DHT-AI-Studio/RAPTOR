"""Keycloak users: accounts, password hashes, attributes (GD-5 consent), role and group memberships.

Source: a Keycloak export of the v0.4 realm (`kc.sh export --realm dhtsolution --users same_file`, or
`different_files`). The Admin REST API cannot read password hashes, so an API-only copy would force
every user to reset their password. The export holds the hashes; keep it like a credential store and
delete it after the migration.

Target: the v0.5 realm, through the Admin REST API's partialImport with ifResourceExists=SKIP. Checked
on Keycloak 26.6: the user id (the JWT `sub`), createdTimestamp, attributes and credentials are kept,
so a user signs in on v0.5 with the same password and the same sub; a second import of the same user
is SKIPPED.

partialImport *creates* a realm role it does not know (checked: importing a user with an unknown
realm role added that role to the realm and to the user). So every role, client role and group is
checked against the target realm first; anything the target does not define is dropped from the user
and reported (role_missing / group_missing / client_missing). The migration never adds a permission.

Left out:
- service accounts (they belong to clients, which v0.5's realm import creates);
- erased users, restricted users (unless --allow-restricted), unmapped users (reported);
- client consents and federated identities (OAuth grants and IdP links are re-established at sign-in).

A target user with the same id that differs from the source, or another user with the same username
or email, is a conflict: reported, never overwritten. (Module 06's realm import itself creates a few
users; one the v0.4 export also has, with other values, shows up here.)

--keycloak-overwrite-existing: a target user with the same id *and* the same
username -- the same account, e.g. one v0.5's realm import seeded and v0.4's users have since changed the
password of -- is replaced by the v0.4 account (partialImport ifResourceExists=OVERWRITE), so its users
keep signing in with what they use on v0.4. Counted as `overwritten`. Anything else that clashes (a
different username under the id, a username or email taken by another account) stays a conflict.

Attributes: a realm whose user profile does not keep unmanaged attributes silently drops them on
import (checked: with no unmanagedAttributePolicy, gdpr_consent_* vanished) -- the GD-5 consent state.
So before importing, every source attribute must be declared in the target's user profile, or the
policy must be ENABLED or ADMIN_EDIT (Module 06 README), and `locale` needs internationalization on.
Otherwise nothing is imported, unless the operator names the attribute with --keycloak-drop-attribute.
After the import every user is read back and compared; a difference is reported.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.checksum import digest, record_hash
from app.config import KeycloakEndpoint
from app.logs import Log, outcome_level, user_ref
from app.mapping import Mapping
from app.subjects import Subjects, decide

DROPPED_FIELDS = ("clientConsents", "federatedIdentities", "socialLinks", "self", "access", "origin")


def load_export(path: Path, realm: str) -> list[dict[str, Any]]:
    """Users of `realm` from a kc.sh export: one realm file with "users", or a directory with
    <realm>-realm.json and <realm>-users-N.json files."""
    files = sorted(path.glob(f"{realm}-*.json")) if path.is_dir() else [path]
    users: list[dict[str, Any]] = []
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        if doc.get("realm") not in (None, realm):
            continue
        users += doc.get("users") or []
    return users


def comparable(user: dict[str, Any]) -> dict[str, Any]:
    """What must be equal on both sides. Credentials are compared by type and creation time: the Admin
    API never returns their secrets."""
    return {
        "id": user.get("id"), "username": user.get("username"), "email": user.get("email"),
        "enabled": user.get("enabled"), "emailVerified": user.get("emailVerified"),
        "firstName": user.get("firstName"), "lastName": user.get("lastName"),
        "createdTimestamp": user.get("createdTimestamp"),
        "attributes": {k: sorted(v) for k, v in (user.get("attributes") or {}).items()},
        "realmRoles": sorted(user.get("realmRoles") or []),
        "clientRoles": {c: sorted(r) for c, r in (user.get("clientRoles") or {}).items() if r},
        "groups": sorted(user.get("groups") or []),
        "requiredActions": sorted(user.get("requiredActions") or []),
        "credentials": sorted((c.get("type"), c.get("createdDate")) for c in user.get("credentials") or []),
    }


@dataclass
class KeycloakResult:
    store: str = "keycloak_users"
    status: str = "pending"
    reason: str | None = None
    source: int = 0
    migrated: int = 0
    unchanged: int = 0
    excluded: Counter = field(default_factory=Counter)
    stopped_users: list[str] = field(default_factory=list)
    dropped: dict[str, list[str]] = field(default_factory=dict)     # source user -> what was dropped
    conflicts: list[str] = field(default_factory=list)
    overwritten: int = 0                 # existing target accounts replaced (--keycloak-overwrite-existing)
    planned: dict[str, dict[str, Any]] = field(default_factory=dict)   # target id -> comparable()

    def as_dict(self) -> dict[str, Any]:
        hashes = [record_hash(v) for v in self.planned.values()]
        return {"store": self.store, "status": self.status, "reason": self.reason, "source": self.source,
                "migrated": self.migrated, "unchanged": self.unchanged, "overwritten": self.overwritten,
                "excluded": dict(self.excluded),
                "stopped_users": self.stopped_users, "dropped": self.dropped, "conflicts": self.conflicts[:50],
                "count": len(hashes), "digest": digest(hashes)}


class Duplicate(RuntimeError):
    """partialImport refused a batch: something in it already exists -- in Keycloak a user id is unique
    across all realms of the server, not only within one."""


class Realm:
    """The target realm through the Admin REST API."""

    def __init__(self, ep: KeycloakEndpoint, timeout: float = 60.0):
        self.ep = ep
        self.base = f"{ep.url.rstrip('/')}/admin/realms/{ep.realm}"
        self._http = httpx.AsyncClient(timeout=timeout)
        self._token: str | None = None

    async def close(self) -> None:
        await self._http.aclose()

    async def _headers(self) -> dict[str, str]:
        if self._token is None:
            r = await self._http.post(
                f"{self.ep.url.rstrip('/')}/realms/{self.ep.admin_realm}/protocol/openid-connect/token",
                data={"grant_type": "password", "client_id": self.ep.admin_client, "username": self.ep.admin_user,
                      "password": self.ep.admin_password})
            if r.status_code >= 400:
                raise RuntimeError(f"Keycloak admin sign-in failed: HTTP {r.status_code}")
            self._token = r.json()["access_token"]
        return {"Authorization": f"Bearer {self._token}"}

    async def get(self, path: str, **params: Any) -> Any:
        r = await self._http.get(f"{self.base}{path}", headers=await self._headers(), params=params)
        if r.status_code == 401:                         # token expired on a long run
            self._token = None
            r = await self._http.get(f"{self.base}{path}", headers=await self._headers(), params=params)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    async def partial_import(self, users: list[dict[str, Any]], if_exists: str = "SKIP") -> dict[str, Any]:
        r = await self._http.post(f"{self.base}/partialImport", headers=await self._headers(),
                                  json={"ifResourceExists": if_exists, "users": users})
        if r.status_code == 409:
            raise Duplicate(r.text[:200])
        if r.status_code >= 400:
            raise RuntimeError(f"partialImport -> HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    async def catalog(self) -> tuple[set[str], dict[str, set[str]], set[str]]:
        """(realm roles, client id -> client roles, group paths) the target defines."""
        roles = {x["name"] for x in await self.get("/roles", max=10000)}
        clients: dict[str, set[str]] = {}
        for c in await self.get("/clients", max=10000):
            clients[c["clientId"]] = {x["name"] for x in await self.get(f"/clients/{c['id']}/roles", max=10000)}
        groups: set[str] = set()

        async def walk(items: list[dict[str, Any]]) -> None:
            for g in items:
                groups.add(g["path"])
                subs = g.get("subGroups") or (await self.get(f"/groups/{g['id']}/children", max=10000)
                                              if g.get("subGroupCount") else [])
                await walk(subs or [])
        await walk(await self.get("/groups", max=10000, briefRepresentation="false") or [])
        return roles, clients, groups

    async def current(self, user_id: str) -> dict[str, Any] | None:
        u = await self.get(f"/users/{user_id}")
        if u is None:
            return None
        mappings = await self.get(f"/users/{user_id}/role-mappings") or {}
        u["realmRoles"] = [x["name"] for x in mappings.get("realmMappings") or []]
        u["clientRoles"] = {}
        for client, entry in (mappings.get("clientMappings") or {}).items():
            u["clientRoles"][client] = [x["name"] for x in entry.get("mappings", [])]
        u["groups"] = [x["path"] for x in await self.get(f"/users/{user_id}/groups") or []]
        u["credentials"] = await self.get(f"/users/{user_id}/credentials") or []
        return u

    async def keeps(self) -> tuple[set[str], str | None, bool]:
        """(attributes the user profile declares, unmanagedAttributePolicy, internationalization on)."""
        profile = await self.get("/users/profile") or {}
        realm = await self.get("") or {}
        return ({a["name"] for a in profile.get("attributes", [])}, profile.get("unmanagedAttributePolicy"),
                bool(realm.get("internationalizationEnabled")))

    async def find(self, **query: str) -> list[dict[str, Any]]:
        return await self.get("/users", exact="true", briefRepresentation="true", **query) or []


class KeycloakMigration:
    def __init__(self, users: list[dict[str, Any]], realm: Realm | None, mapping: Mapping, subjects: Subjects, *,
                 log: Log, dry_run: bool, allow_restricted: bool = False, only: set[str] | None = None,
                 batch: int = 50, compare_target: bool = True, drop_attributes: set[str] | None = None,
                 overwrite_existing: bool = False):
        self.users, self.realm, self.mapping, self.subjects = users, realm, mapping, subjects
        self.compare_target = compare_target   # False: plan for reconcile -- target catalog, no per-user reads
        self.drop_attributes = drop_attributes or set()
        self.overwrite_existing = overwrite_existing
        self.log, self.dry_run, self.allow_restricted, self.only, self.batch = log, dry_run, allow_restricted, only, batch
        self.result = KeycloakResult()

    def _prepare(self, user: dict[str, Any], target: str, catalog) -> dict[str, Any]:
        roles, clients, groups = catalog
        out = {k: v for k, v in user.items() if k not in DROPPED_FIELDS}
        out["id"] = target
        dropped: list[str] = [f"attribute:{a}" for a in user.get("attributes") or {} if a in self.drop_attributes]
        if dropped:
            out["attributes"] = {k: v for k, v in user["attributes"].items() if k not in self.drop_attributes}
        if roles is not None:                          # without a target (dry run on the source only) nothing to check
            out["realmRoles"] = [n for n in user.get("realmRoles") or [] if n in roles]
            dropped += [f"role:{n}" for n in user.get("realmRoles") or [] if n not in roles]
            out["clientRoles"] = {}
            for client, names in (user.get("clientRoles") or {}).items():
                known = clients.get(client)
                keep = [n for n in names if known is not None and n in known]
                dropped += [f"{'role' if known is not None else 'client'}:{client}/{n}" for n in names if n not in keep]
                if keep:
                    out["clientRoles"][client] = keep
            out["groups"] = [g for g in user.get("groups") or [] if g in groups]
            dropped += [f"group:{g}" for g in user.get("groups") or [] if g not in groups]
        if dropped:
            self.result.dropped[user["id"]] = dropped
        return out

    async def run(self) -> KeycloakResult:
        r = self.result
        try:
            catalog = await self.realm.catalog() if self.realm is not None else (None, None, None)
            if self.realm is not None:
                await self._check_attributes()
            todo: list[dict[str, Any]] = []
            replace: list[dict[str, Any]] = []     # same account already in the target, v0.4's wins
            for user in self.users:
                if self.only is not None and user.get("id") not in self.only:
                    continue
                r.source += 1
                if user.get("serviceAccountClientId"):
                    r.excluded["service_account"] += 1
                    continue
                d = decide(user["id"], self.mapping, self.subjects, self.allow_restricted)
                if d.action == "unresolved":
                    r.stopped_users.append(user["id"])
                    continue
                if d.action != "migrate":
                    r.excluded[{"prohibited": "erased", "excluded": "by_decision"}.get(d.action, "restricted")] += 1
                    continue
                prepared = self._prepare(user, d.target, catalog)
                want = comparable(prepared)
                state = await self._state(prepared, want) if self.realm is not None and self.compare_target else "new"
                if state not in ("new", "overwrite"):
                    continue
                r.planned[d.target] = want
                (replace if state == "overwrite" else todo).append(prepared)
            r.migrated = len(todo)
            r.overwritten = len(replace)
            if not self.dry_run:
                for i in range(0, len(todo), self.batch):
                    await self._import(todo[i:i + self.batch])
                for user in replace:
                    await self.realm.partial_import([user], if_exists="OVERWRITE")
                for user in todo + replace:            # read back: what Keycloak kept is what counts
                    if user["id"] not in r.planned:
                        continue
                    have = comparable(await self.realm.current(user["id"]) or {})
                    want = r.planned[user["id"]]
                    differ = sorted(k for k in want if have.get(k) != want[k])
                    if differ:
                        r.conflicts.append(f"{user_ref(user['id'])}: imported, but the target keeps different {differ}")
            r.status = "dry_run" if self.dry_run else "done"
        except _Stop as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                       # noqa: BLE001
            r.status, r.reason = "failed", f"{type(exc).__name__}: {str(exc)[:200]}"
        self.log.event("keycloak_users", level=outcome_level(r.status),
                       status=r.status, why=r.reason, source=r.source, migrated=r.migrated, unchanged=r.unchanged,
                       excluded=dict(r.excluded), held_back=len(r.stopped_users), conflicts=len(r.conflicts),
                       users_with_dropped_memberships=len(r.dropped))
        return r

    async def _import(self, batch: list[dict[str, Any]]) -> None:
        """A batch is all or nothing; when one account in it clashes, import the others one by one."""
        try:
            await self.realm.partial_import(batch)
            return
        except Duplicate:
            if len(batch) == 1:
                user = batch[0]
                self.result.migrated -= 1
                self.result.planned.pop(user["id"], None)
                self.result.conflicts.append(f"{user_ref(user['id'])}: Keycloak refused it as a duplicate -- the id, "
                                             "username or email is taken, possibly in another realm of this server")
                return
        for user in batch:
            await self._import([user])

    async def _check_attributes(self) -> None:
        declared, policy, i18n = await self.realm.keeps()
        moving = [u for u in self.users if not u.get("serviceAccountClientId")
                  and (self.only is None or u.get("id") in self.only)        # the same users as run()'s own loop
                  and decide(u["id"], self.mapping, self.subjects, self.allow_restricted).action == "migrate"]
        names = {a for u in moving for a in (u.get("attributes") or {})} - self.drop_attributes
        lost = sorted(a for a in names if a not in declared and not (a == "locale" and i18n)
                      and (a == "locale" or policy not in ("ENABLED", "ADMIN_EDIT")))
        if lost:
            raise _Stop(f"the target realm would drop user attributes {lost} (unmanagedAttributePolicy={policy}, "
                        f"internationalization={'on' if i18n else 'off'}); set the policy to ADMIN_EDIT as the "
                        "Module 06 README says, or name them with --keycloak-drop-attribute")

    async def _state(self, prepared: dict[str, Any], want: dict[str, Any]) -> str:
        """new | unchanged | overwrite | conflict (and records unchanged and conflict)."""
        r = self.result
        current = await self.realm.current(prepared["id"])
        if current is not None:
            if record_hash(comparable(current)) == record_hash(want):
                r.unchanged += 1
                r.planned[prepared["id"]] = want
                return "unchanged"
            if self.overwrite_existing and current.get("username") == prepared.get("username"):
                return "overwrite"
            r.conflicts.append(f"{user_ref(prepared['id'])}: a user with this id exists and differs; not overwritten")
            return "conflict"
        for key in ("username", "email"):
            if prepared.get(key) and await self.realm.find(**{key: prepared[key]}):
                r.conflicts.append(f"{user_ref(prepared['id'])}: another user has this {key}; not imported")
                return "conflict"
        return "new"


class _Stop(Exception):
    pass


async def reconcile(realm: Realm, plan: KeycloakResult, subjects: Subjects, users: list[dict[str, Any]],
                    mapping: Mapping, allow_restricted: bool = False, examples: int = 5) -> dict[str, Any]:
    missing, changed = [], []
    fields: Counter = Counter()                        # which fields differ (names only, never values)
    for target, want in plan.planned.items():
        current = await realm.current(target)
        if current is None:
            missing.append(user_ref(target))
            continue
        have = comparable(current)
        if record_hash(have) != record_hash(want):
            changed.append(user_ref(target))
            fields.update(k for k in want if have.get(k) != want[k])
    async def copied(u: dict[str, Any]) -> bool:
        """A copy of this source account under its mapped id (the whole mapping, so a pilot's reconcile checks
        everyone). The mapped id may be an account v0.5 already had: a copy has the same username and creation time."""
        target = mapping.actor_target(u["id"])
        have = await realm.get(f"/users/{target}") if target else None
        return bool(have) and have.get("username") == u.get("username") \
            and have.get("createdTimestamp") == u.get("createdTimestamp")

    # Erased and restricted (GDPR Art. 18) accounts must not be in the target realm.
    leaked = [user_ref(u["id"]) for u in users if u["id"] in subjects.erased
              and (await realm.get(f"/users/{u['id']}") or await copied(u))]
    restricted = [user_ref(u["id"]) for u in users if u["id"] in subjects.restricted and u["id"] not in subjects.erased
                  and not allow_restricted and await copied(u)]
    # A plan that stopped, or left users unresolved or in conflict, checked only part of the accounts: an
    # empty missing/changed list then proves nothing. (Every user excluded on purpose is still a full plan.)
    incomplete = plan.status not in ("dry_run", "done") or bool(plan.stopped_users or plan.conflicts)
    return {"store": "keycloak_users",
            "match": not incomplete and not missing and not changed and not leaked and not restricted,
            "plan_status": plan.status, "plan_incomplete": incomplete,
            "restricted_present_in_target": restricted,
            "planned": len(plan.planned), "missing_in_target": len(missing), "changed": len(changed),
            "changed_examples": changed[:examples], "changed_fields": dict(fields), "erased_present_in_target": leaked}
