"""Keycloak accounts, replayed: v0.5 -> v0.4.

The forward migration kept every account's id (the JWT `sub`), createdTimestamp, attributes and
credential types, so replaying is the same partialImport mechanism with source and target
swapped: read a kc.sh export of the v0.5 realm, import it into the v0.4 realm. An account lands
under the id it already has, so a user signs in on v0.4 with the same password and the same sub.

The export is the source because the Admin REST API cannot read password hashes -- an API-only
copy would force every user to reset. Keep the export like a credential store and delete it once
the replay is done. The export's realm name must equal DST_KEYCLOAK_REALM: the rollback tool has
no separate --keycloak-realm, so load_export globs the target realm's files (both default to
dhtsolution); a v0.5 realm named otherwise would load 0 users and the leg stops, naming the target.

Roles, client roles and groups the v0.4 realm does not define are dropped from the account and
counted (partialImport would otherwise CREATE a role it does not know -- the replay never adds a
permission). Service accounts, client consents and federated identities are left out, as in the
forward move. The forward move rewrote each account's id to its v0.5 sub; the replay writes it
back under the v0.4 sub the mapping gives. A v0.4 account there that differs is the same person
changed on v0.5 (a new password, a consent stamp, an email) and is overwritten with the v0.5
account (partialImport OVERWRITE).
OVERWRITE deletes and recreates the account, so the v0.4 account's identity-provider links and
client consents -- never in the replayed representation -- are read first and carried into it, and
read back after; its sessions end (a rollback signs everyone out anyway). Another account holding
the same username or email is a conflict: reported, never overwritten.

Read back after import: what v0.4 keeps is what counts.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app import rules
from app import subjects as subjects_mod

DROPPED_FIELDS = ("clientConsents", "federatedIdentities", "socialLinks", "self", "access", "origin")


class Duplicate(RuntimeError):
    """partialImport refused the batch: something in it already exists -- in Keycloak a user id
    is unique across all realms of the server, not only within one."""


class _Stop(Exception):
    """A condition the operator must fix before the replay can run (the forward tool's _Stop)."""


def load_export(path: Path, realm: str) -> list[dict[str, Any]]:
    """Users of `realm` from a kc.sh export: one realm file with "users", or a directory of them."""
    files = sorted(path.glob(f"{realm}-*.json")) if path.is_dir() else [path]
    users: list[dict[str, Any]] = []
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        if doc.get("realm") not in (None, realm):
            continue
        users += doc.get("users") or []
    return users


def comparable(user: dict[str, Any]) -> dict[str, Any]:
    """What must be equal on both sides. Credentials are compared by type and creation time: the
    Admin API never returns their secrets."""
    return {
        "id": user.get("id"), "username": user.get("username"), "email": user.get("email"),
        "enabled": user.get("enabled"), "emailVerified": user.get("emailVerified"),
        "firstName": user.get("firstName"), "lastName": user.get("lastName"),
        "createdTimestamp": user.get("createdTimestamp"),
        "attributes": {k: sorted(v) for k, v in (user.get("attributes") or {}).items()},
        "realmRoles": sorted(user.get("realmRoles") or []),
        "clientRoles": {c: sorted(r) for c, r in (user.get("clientRoles") or {}).items() if r},
        # an export lists groups by name, the Admin API by path -- normalize both to the name
        "groups": sorted(g.rsplit("/", 1)[-1] for g in user.get("groups") or []),
        "requiredActions": sorted(user.get("requiredActions") or []),
        # str() on both parts: a credential whose createdDate is None must not crash the sort
        "credentials": sorted((str(c.get("type")), str(c.get("createdDate")))
                              for c in user.get("credentials") or []),
    }


class Realm:
    """The v0.4 target realm through the Admin REST API."""

    def __init__(self, url: str, realm: str, admin_user: str, admin_password: str, *,
                 admin_realm: str = "master", admin_client: str = "admin-cli", timeout: float = 60.0):
        self.url, self.realm = url.rstrip("/"), realm
        self.admin_realm, self.admin_client = admin_realm, admin_client
        self.admin_user, self.admin_password = admin_user, admin_password
        self.base = f"{self.url}/admin/realms/{self.realm}"
        self._http = httpx.AsyncClient(timeout=timeout)
        self._token: str | None = None

    async def close(self) -> None:
        await self._http.aclose()

    async def _headers(self) -> dict[str, str]:
        if self._token is None:
            r = await self._http.post(
                f"{self.url}/realms/{self.admin_realm}/protocol/openid-connect/token",
                data={"grant_type": "password", "client_id": self.admin_client,
                      "username": self.admin_user, "password": self.admin_password})
            if r.status_code >= 400:
                raise RuntimeError(f"Keycloak admin sign-in failed: HTTP {r.status_code}")
            self._token = r.json()["access_token"]
        return {"Authorization": f"Bearer {self._token}"}

    async def get(self, path: str, **params: Any) -> Any:
        r = await self._http.get(f"{self.base}{path}", headers=await self._headers(), params=params)
        if r.status_code == 401:
            self._token = None
            r = await self._http.get(f"{self.base}{path}", headers=await self._headers(), params=params)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    async def partial_import(self, users: list[dict[str, Any]], policy: str = "SKIP") -> Any:
        body = {"ifResourceExists": policy, "users": users}
        r = await self._http.post(f"{self.base}/partialImport", headers=await self._headers(), json=body)
        if r.status_code == 401:
            # the admin token lives 60 s by default; a long replay outlives it -- refresh once,
            # as get() does (a 401 is refused before anything is imported)
            self._token = None
            r = await self._http.post(f"{self.base}/partialImport", headers=await self._headers(), json=body)
        if r.status_code == 409:
            raise Duplicate(r.text[:200])
        if r.status_code >= 400:
            raise RuntimeError(f"partialImport -> HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    async def keeps(self) -> tuple[set[str], str | None, bool]:
        """(attributes the user profile declares, unmanagedAttributePolicy, internationalization on)."""
        profile = await self.get("/users/profile") or {}
        realm = await self.get("") or {}
        return ({a["name"] for a in profile.get("attributes", [])}, profile.get("unmanagedAttributePolicy"),
                bool(realm.get("internationalizationEnabled")))

    async def catalog(self) -> tuple[set[str], dict[str, set[str]], set[str]]:
        """(realm roles, client id -> client roles, group names and paths) v0.4 defines --
        an export lists a user's groups by name, the Admin API by path, so both are kept."""
        roles = {x["name"] for x in await self.get("/roles", max=10000)}
        clients: dict[str, set[str]] = {}
        for c in await self.get("/clients", max=10000):
            clients[c["clientId"]] = {x["name"] for x in await self.get(f"/clients/{c['id']}/roles", max=10000)}
        groups: set[str] = set()

        async def walk(items: list[dict[str, Any]]) -> None:
            for g in items:
                groups.add(g["path"])
                groups.add(g["name"])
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

    async def links(self, user_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The account's identity-provider links and client consents, in partialImport's shape."""
        fed = [{k: f[k] for k in ("identityProvider", "userId", "userName") if k in f}
               for f in await self.get(f"/users/{user_id}/federated-identity") or []]
        consents = [{"clientId": c["clientId"],
                     "grantedClientScopes": [g if isinstance(g, str) else g.get("name")
                                             for g in c.get("grantedClientScopes") or []],
                     **{k: c[k] for k in ("createdDate", "lastUpdatedDate") if k in c}}
                    for c in await self.get(f"/users/{user_id}/consents") or []]
        return fed, consents

    async def _send(self, method: str, path: str, **kw: Any) -> None:
        r = await self._http.request(method, f"{self.base}{path}", headers=await self._headers(), **kw)
        if r.status_code == 401:
            self._token = None
            r = await self._http.request(method, f"{self.base}{path}", headers=await self._headers(), **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path.split('/')[1]} -> HTTP {r.status_code}")

    async def list_accounts(self, page: int = 100) -> list[dict[str, Any]]:
        """Every account in the realm, service accounts included."""
        out: list[dict[str, Any]] = []
        while batch := await self.get("/users", first=len(out), max=page, briefRepresentation="false"):
            out += batch
            if len(batch) < page:
                break
        return out

    async def disable(self, user_id: str) -> None:
        """enabled=false: the account and everything on it stay; sign-in is refused. Reversible."""
        await self._send("PUT", f"/users/{user_id}", json={"enabled": False})

    async def logout(self, user_id: str) -> None:
        """End the account's sessions, so its refresh tokens stop working."""
        await self._send("POST", f"/users/{user_id}/logout")

    async def client(self, client_id: str) -> dict[str, Any] | None:
        found = await self.get("/clients", clientId=client_id) or []
        return found[0] if found else None

    async def disable_client(self, client_id: str) -> None:
        """enabled=false on the whole representation: its secret and roles stay. Reversible."""
        rep = await self.client(client_id)
        if rep is not None:
            await self._send("PUT", f"/clients/{rep['id']}", json={**rep, "enabled": False})

    async def find(self, **query: str) -> list[dict[str, Any]]:
        return await self.get("/users", exact="true", briefRepresentation="true", **query) or []


@dataclass
class ReplayResult:
    store: str = "keycloak_users"
    status: str = "pending"              # done | dry_run | no_data | stopped | failed
    reason: str | None = None
    source: int = 0
    replayed: int = 0
    overwritten: int = 0                 # same id, changed on v0.5: replaced with the v0.5 account
    unchanged: int = 0
    excluded: Counter = field(default_factory=Counter)
    dropped: dict[str, list[str]] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)     # accounts NOT rolled back (refused)
    readback: list[str] = field(default_factory=list)      # accounts rolled back, v0.4 keeps different
    disabled: list[tuple[str, str]] = field(default_factory=list)   # (v0.4 id, why) left disabled on v0.4
    disable_failed: list[str] = field(default_factory=list)          # v0.4 ids still enabled after the attempt
    links_lost: list[str] = field(default_factory=list)              # overwritten, an IdP link or consent gone
    kept_disabled: list[str] = field(default_factory=list)           # disabled on v0.4 already: left disabled
    clients_disabled: list[tuple[str, str]] = field(default_factory=list)  # (MCP client_id, owner v0.4 id)
    mcp_checked: bool = False             # False: no agent registry given, MCP agents not looked at
    planned: dict[str, dict[str, Any]] = field(default_factory=dict)
    target_current: dict[str, dict[str, Any]] = field(default_factory=dict)   # id -> what v0.4 holds now

    def as_dict(self) -> dict[str, Any]:
        return {"store": self.store, "status": self.status, "reason": self.reason, "source": self.source,
                "replayed": self.replayed, "overwritten": self.overwritten, "unchanged": self.unchanged,
                "excluded": dict(self.excluded),
                "dropped": self.dropped, "conflicts": self.conflicts[:50], "readback": self.readback[:50],
                "disabled": len(self.disabled), "disable_failed": len(self.disable_failed),
                "links_lost": self.links_lost[:50], "kept_disabled": self.kept_disabled[:50],
                "mcp_clients_disabled": (len(self.clients_disabled) if self.mcp_checked
                                         else "not checked: DST_MCP_REDIS_URL is not set")}


class ReplayKeycloak:
    """Replay a v0.5 Keycloak export into the v0.4 realm."""

    def __init__(self, users: list[dict[str, Any]], realm: Realm, mapping, subjects: subjects_mod.Subjects,
                 *, dry_run: bool, allow_restricted: bool = False, batch: int = 50,
                 mcp_owners: dict[str, str] | None = None):
        self.users, self.realm = users, realm
        self.mcp_owners = mcp_owners      # MCP client_id -> the v0.4 id that registered it; None: unknown
        self.mapping, self.subjects = mapping, subjects
        self.dry_run, self.allow_restricted, self.batch = dry_run, allow_restricted, batch
        self.result = ReplayResult()
        self._links: dict[str, tuple[list[str], list[str]]] = {}   # overwritten id -> (IdPs, consent clients)

    async def _disable_accounts(self) -> None:
        """Every v0.4 account rules.disable_reason names: disabled and logged out, read back.
        The account and its data stay; the list says what a person does next."""
        r = self.result
        on_v05 = {u["id"] for u in self.users}
        for cur in await self.realm.list_accounts():
            if cur.get("serviceAccountClientId"):
                continue                      # a v0.4 service's own account
            v04 = cur["id"]
            why = rules.disable_reason(self.mapping.pairs.get(v04, v04), self.subjects, on_v05)
            if why is None:
                continue
            if why == "absent_on_v05" and v04 in self.mapping.excluded:
                # never migrated, so v0.5 did not delete it: disabled all the same, listed apart
                note = " ".join(self.mapping.excluded[v04].split())
                why = f"not_migrated: {note}"
            r.disabled.append((v04, why))
            if self.dry_run:
                continue
            try:                              # one refused call must not leave the rest enabled
                if cur.get("enabled", True):
                    await self.realm.disable(v04)
                await self.realm.logout(v04)
                still = (await self.realm.current(v04) or {}).get("enabled", True)
            except Exception:                 # noqa: BLE001
                still = True
            if still:
                r.disable_failed.append(v04)
        await self._disable_agents()

    async def _disable_agents(self) -> None:
        """An MCP agent signs in as its Keycloak client, not as its owner: a disabled owner's
        clients are disabled too, read back."""
        r = self.result
        if self.mcp_owners is None:
            return
        r.mcp_checked = True
        owners = {v04 for v04, _ in r.disabled}
        for client_id, owner in sorted(self.mcp_owners.items()):
            if owner not in owners:
                continue
            rep = await self.realm.client(client_id)
            if rep is None:
                continue                      # registered once, the client is gone since
            r.clients_disabled.append((client_id, owner))
            if self.dry_run:
                continue
            try:
                if rep.get("enabled", True):
                    await self.realm.disable_client(client_id)
                still = (await self.realm.client(client_id) or {}).get("enabled", True)
            except Exception:                 # noqa: BLE001
                still = True
            if still:
                r.disable_failed.append(f"client:{client_id}")

    def _prepare(self, user: dict[str, Any], catalog) -> dict[str, Any]:
        roles, clients, groups = catalog
        out = {k: v for k, v in user.items() if k not in DROPPED_FIELDS}
        dropped: list[str] = []
        if roles is not None:
            out["realmRoles"] = [n for n in user.get("realmRoles") or [] if n in roles]
            dropped += [f"role:{n}" for n in user.get("realmRoles") or [] if n not in roles]
            out["clientRoles"] = {}
            for client, names in (user.get("clientRoles") or {}).items():
                known = clients.get(client)
                keep = [n for n in names if known is not None and n in known]
                dropped += [f"{'role' if known is not None else 'client'}:{client}/{n}"
                            for n in names if n not in keep]
                if keep:
                    out["clientRoles"][client] = keep
            out["groups"] = [g for g in user.get("groups") or [] if g in groups]
            dropped += [f"group:{g}" for g in user.get("groups") or [] if g not in groups]
        if dropped:
            self.result.dropped[user["id"]] = dropped
        return out

    async def _check_attributes(self) -> None:
        """The forward tool's guard, before the first import: a realm whose user profile would
        DROP an unmanaged attribute (GDPR's gdpr_consent_*, or locale without i18n) loses it
        with no repair path -- partialImport always SKIPs an existing id."""
        declared, policy, i18n = await self.realm.keeps()
        moving = [u for u in self.users if not u.get("serviceAccountClientId")
                  and rules.decide(u["id"], self.mapping, self.subjects,
                                          self.allow_restricted).action == "reverse"]
        names = {a for u in moving for a in (u.get("attributes") or {})}
        lost = sorted(a for a in names if a not in declared and not (a == "locale" and i18n)
                      and (a == "locale" or policy not in ("ENABLED", "ADMIN_EDIT")))
        if lost:
            raise _Stop(f"the v0.4 realm would drop user attributes {lost} "
                        f"(unmanagedAttributePolicy={policy}, internationalization={'on' if i18n else 'off'}); "
                        "set the v0.4 realm's user profile unmanagedAttributePolicy to ADMIN_EDIT first "
                        "(rollback runbook, data step)")

    async def _import(self, batch: list[dict[str, Any]], policy: str = "SKIP") -> None:
        """A batch is all or nothing; when one account in it clashes, import the others one by one."""
        r = self.result
        try:
            await self.realm.partial_import(batch, policy)
            return
        except Duplicate:
            if len(batch) == 1:
                user = batch[0]
                if policy == "OVERWRITE":
                    r.overwritten -= 1
                else:
                    r.replayed -= 1
                r.planned.pop(user["id"], None)
                r.conflicts.append(f"{user['id']}: Keycloak refused it as a duplicate -- the id, "
                                   "username or email is taken, possibly in another realm of this server")
                return
        for user in batch:
            await self._import([user], policy)

    async def run(self) -> ReplayResult:
        r = self.result
        try:
            catalog = await self.realm.catalog()
            await self._check_attributes()
            todo: list[dict[str, Any]] = []
            changed: list[dict[str, Any]] = []
            for user in self.users:
                r.source += 1
                if user.get("serviceAccountClientId"):
                    r.excluded["service_account"] += 1
                    continue
                d = rules.decide(user["id"], self.mapping, self.subjects, self.allow_restricted)
                if d.action != "reverse":
                    r.excluded[d.action] += 1        # erased / restricted / no v0.4 user maps back
                    continue
                prepared = self._prepare(user, catalog)
                if rules.disable_reason(user["id"], self.subjects, {user["id"]}):
                    prepared["enabled"] = False     # never enabled on v0.4, not even for a moment
                # the forward move rewrote the id to the v0.5 sub (data-migration keycloak.py);
                # every other leg reverses this user's data under the v0.4 sub, so the account must too
                prepared["id"] = d.target
                want = comparable(prepared)
                clash = None
                for key in ("username", "email"):
                    if prepared.get(key) and any(u.get("id") != d.target
                                                 for u in await self.realm.find(**{key: prepared[key]})):
                        clash = key
                        break
                if clash:
                    r.conflicts.append(f"{d.target}: another v0.4 user has this {clash}; not imported")
                    continue
                current = await self.realm.current(d.target)
                if current is not None:
                    if current.get("enabled") is False and prepared.get("enabled") is not False:
                        # disabled on v0.4 (an objection, a hold, an earlier run): a re-run
                        # must not turn it back on -- enabling is a person's decision
                        prepared["enabled"] = False
                        want = comparable(prepared)
                        r.kept_disabled.append(d.target)
                    if comparable(current) == want:
                        r.unchanged += 1
                        r.planned[d.target] = want
                        continue
                    # the v0.4 account this v0.5 one came from, changed on v0.5.
                    # OVERWRITE recreates the account: keep what only v0.4 holds
                    fed, consents = await self.realm.links(prepared["id"])
                    if fed:
                        prepared["federatedIdentities"] = fed
                    if consents:
                        prepared["clientConsents"] = consents
                    r.planned[d.target] = want
                    self._links[d.target] = (sorted(f.get("identityProvider", "") for f in fed),
                                             sorted(c.get("clientId", "") for c in consents))
                    changed.append(prepared)
                    continue
                r.planned[prepared["id"]] = want
                todo.append(prepared)
            r.replayed, r.overwritten = len(todo), len(changed)
            if not self.dry_run:
                for i in range(0, len(todo), self.batch):
                    await self._import(todo[i:i + self.batch])
                for i in range(0, len(changed), self.batch):
                    await self._import(changed[i:i + self.batch], "OVERWRITE")
                for uid in sorted(r.planned):           # read back: what v0.4 keeps is what counts
                    want = r.planned[uid]
                    have = comparable(await self.realm.current(uid) or {})
                    r.target_current[uid] = have
                    differ = sorted(k for k in want if have.get(k) != want[k])
                    if differ:
                        r.readback.append(f"{uid}: imported, but v0.4 keeps different {differ}")
                for uid, (idps, clients) in sorted(self._links.items()):
                    if uid not in r.planned:
                        continue
                    fed, consents = await self.realm.links(uid)
                    kept = sorted(f.get("identityProvider", "") for f in fed)
                    kept_c = sorted(c.get("clientId", "") for c in consents)
                    # a lost IdP link locks out a user who signs in only through it: a failure
                    if kept != idps:
                        r.links_lost.append(f"{uid}: identity-provider links {idps} -> {kept}")
                    if kept_c != clients:
                        r.links_lost.append(f"{uid}: client consents {clients} -> {kept_c}")
            r.status = "dry_run" if self.dry_run else "done"
        except _Stop as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                        # noqa: BLE001
            r.status, r.reason = "failed", f"{type(exc).__name__}: {str(exc)[:200]}"
        # whatever happened above: an account that must not sign in is disabled all the same
        try:
            await self._disable_accounts()
        except Exception as exc:                        # noqa: BLE001
            r.disable_failed.append(f"disable step: {type(exc).__name__}: {str(exc)[:200]}")
        return r
