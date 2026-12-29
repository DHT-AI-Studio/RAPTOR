"""Keycloak accounts, end to end: a kc.sh-style export of the rehearsal users into a fresh realm."""
from __future__ import annotations

import json

import httpx
import pytest
from app import __main__ as cli
from app import rehearsal

pytestmark = pytest.mark.asyncio


async def run(*argv: str) -> int:
    ns = cli.parser().parse_args(list(argv))
    return await (cli.cmd_run if ns.command == "run" else cli.cmd_reconcile)(ns)


def report(ds, mode: str) -> dict:
    newest = max(ds.reports.glob(f"*.{mode}.json"), key=lambda p: p.stat().st_mtime_ns)
    return json.loads(newest.read_text(encoding="utf-8"))["keycloak"]


def kc_args(ds, export, command: str, *extra: str, drop_locale: bool = True) -> list[str]:
    # the rehearsal realm, like Module 06's, has internationalization off: alice's locale is dropped on purpose
    drop = ("--keycloak-drop-attribute", "locale") if drop_locale else ()
    return ds.args(command, "--stores", "keycloak", "--keycloak-export", str(export.parent),
                   "--keycloak-realm", export.name.split("-")[0], *drop, *extra)


async def admin_get(ep, path: str):
    async with httpx.AsyncClient(timeout=30) as http:
        h = await rehearsal._admin_headers(http, ep)
        r = await http.get(f"{ep.url}/admin/realms/{ep.realm}{path}", headers=h)
        return r.json() if r.status_code == 200 else None


async def test_dry_run_plans_accounts_and_reports_what_would_be_dropped(kc_dataset):
    ds, ep, export = kc_dataset
    assert await run(*kc_args(ds, export, "run", "--dry-run")) == 2          # erin is unmapped
    kc = report(ds, "dry_run")
    assert kc["source"] == 6 and kc["migrated"] == 2
    assert kc["excluded"] == {"service_account": 1, "erased": 1, "restricted": 1}
    assert kc["stopped_users"] == [ds.users.src("erin")]
    assert sorted(kc["dropped"][ds.users.src("alice")]) == [
        "attribute:locale", "client:ghost-client/anything", "group:/ghost-group", "role:ghost-admin",
        "role:raptor-gateway/ghost-role"]
    assert await admin_get(ep, "/users/count") == 0


async def test_accounts_move_with_their_passwords_and_no_new_permissions(kc_dataset):
    ds, ep, export = kc_dataset
    await run(*kc_args(ds, export, "run"))
    assert report(ds, "run")["status"] == "done"
    alice, bob = ds.users.dst("alice"), ds.users.dst("bob")
    assert await rehearsal.sign_in(ep, "rh-alice", "pw-alice") == alice      # same password, the mapped sub
    assert await rehearsal.sign_in(ep, "rh-alice", "wrong") is None
    for gone in ("carol", "dave", "erin"):
        assert await rehearsal.sign_in(ep, f"rh-{gone}", f"pw-{gone}") is None
    user = await admin_get(ep, f"/users/{alice}")
    assert user["attributes"]["gdpr_consent_face_detection"] == ["false"] and user["createdTimestamp"] == 1_760_000_000_000
    assert [r["name"] for r in await admin_get(ep, f"/users/{alice}/role-mappings/realm")] == ["user"]
    assert "ghost-admin" not in {r["name"] for r in await admin_get(ep, "/roles")}       # never created
    assert [g["path"] for g in await admin_get(ep, f"/users/{alice}/groups")] == ["/staff"]
    assert await admin_get(ep, f"/users/{alice}/federated-identity") == []
    assert (await admin_get(ep, f"/users/{bob}"))["requiredActions"] == ["UPDATE_PASSWORD"]
    assert await admin_get(ep, "/users?username=service-account-raptor-gateway&exact=true") != [
        {"id": ds.users.src("svc")}]
    assert await run(*kc_args(ds, export, "reconcile")) == 0
    assert report(ds, "reconcile")["match"]


async def test_a_rerun_skips_and_an_existing_account_is_never_overwritten(kc_dataset):
    ds, ep, export = kc_dataset
    async with httpx.AsyncClient(timeout=30) as http:            # someone already has alice's username on v0.5
        h = await rehearsal._admin_headers(http, ep)
        r = await http.post(f"{ep.url}/admin/realms/{ep.realm}/users", headers=h,
                            json={"username": "rh-alice", "enabled": True, "firstName": "Other"})
        assert r.status_code == 201
    await run(*kc_args(ds, export, "run"))
    first = report(ds, "run")
    assert first["migrated"] == 1 and len(first["conflicts"]) == 1 and "username" in first["conflicts"][0]
    assert await admin_get(ep, f"/users/{ds.users.dst('alice')}") is None
    await run(*kc_args(ds, export, "run"))
    second = report(ds, "run")
    assert second["migrated"] == 0 and second["unchanged"] == 1
    assert await admin_get(ep, "/users/count") == 2               # the other user and bob, nothing doubled


async def test_nothing_is_imported_when_the_realm_would_drop_attributes(kc_dataset):
    ds, ep, export = kc_dataset
    assert await run(*kc_args(ds, export, "run", drop_locale=False)) == 2
    kc = report(ds, "run")
    assert kc["status"] == "stopped" and "['locale']" in kc["reason"]
    async with httpx.AsyncClient(timeout=30) as http:          # a realm left without Module 06's ADMIN_EDIT
        h = await rehearsal._admin_headers(http, ep)
        profile = (await http.get(f"{ep.url}/admin/realms/{ep.realm}/users/profile", headers=h)).json()
        profile.pop("unmanagedAttributePolicy")
        (await http.put(f"{ep.url}/admin/realms/{ep.realm}/users/profile", headers=h, json=profile)).raise_for_status()
    assert await run(*kc_args(ds, export, "run")) == 2
    kc = report(ds, "run")
    assert kc["status"] == "stopped" and "gdpr_consent_face_detection" in kc["reason"]
    assert await admin_get(ep, "/users/count") == 0
