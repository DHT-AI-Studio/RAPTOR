"""Sync Keycloak authorization resource URIs, the realm's unmanaged
user-attribute policy (GD-5's gdpr_consent_* attributes), the realm roles that must
exist (DESIRED_REALM_ROLES), and the realm roles built-in accounts must hold
(DESIRED_REALM_ROLE_GRANTS), via Admin REST API.

Usage:
    python sync_resources.py                     # dry-run, shows current vs desired
    python sync_resources.py --apply             # apply changes
    python sync_resources.py --apply --verbose   # apply + show full diff

Environment variables (all have defaults matching .env.example):
    KEYCLOAK_URL              default: http://localhost:8080
    KEYCLOAK_ADMIN_USERNAME   default: admin
    KEYCLOAK_ADMIN_PASSWORD   (required)
    KEYCLOAK_REALM            default: dhtsolution
    KEYCLOAK_CLIENT_ID        default: raptor
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import requests

from app.core.config import settings

# ---------------------------------------------------------------------------
# Config from environment
# ---------------------------------------------------------------------------
KC_URL    = settings.KEYCLOAK_URL.rstrip("/")
KC_ADMIN  = settings.PERMANENT_MASTER_ADMIN_USER
KC_PASS   = settings.PERMANENT_ADMIN_PASSWORD
KC_REALM  = settings.KEYCLOAK_REALM
KC_CLIENT = settings.KEYCLOAK_CLIENT_ID


def _uris_from_env(env_var: str, fallback: list[str]) -> list[str]:
    raw = os.getenv(env_var, "").strip()
    if raw:
        return [u.strip() for u in raw.split(",") if u.strip()]
    return fallback


# Only used if KEYCLOAK_INFERENCE_URIS / KEYCLOAK_FINETUNING_URIS are unset —
# normal deployments set both from .env.example, where the paths are built
# from the shared API_VERSION var instead of being repeated here.
_API_VERSION = os.getenv("API_VERSION", "0.5")

DESIRED_RESOURCES: dict[str, list[str]] = {
    "raptor:inference:resource": _uris_from_env(
        "KEYCLOAK_INFERENCE_URIS",
        [
            f"/api/{_API_VERSION}/search/*",
            f"/api/{_API_VERSION}/asset/*",
            f"/api/{_API_VERSION}/processing/*",
            f"/api/{_API_VERSION}/chat/*",
            f"/api/{_API_VERSION}/docagent/*",
            f"/api/{_API_VERSION}/sync/*",
            f"/api/{_API_VERSION}/a2a/*",
            f"/api/{_API_VERSION}/memory/*",
            f"/api/{_API_VERSION}/personal-db/*",
            f"/api/{_API_VERSION}/identity/*",
            f"/api/{_API_VERSION}/temporal/*",
            f"/api/{_API_VERSION}/mcp/*",
            f"/api/{_API_VERSION}/benchmark/*",
            f"/api/{_API_VERSION}/guardrail/*",
            f"/api/{_API_VERSION}/gdpr/*",
            f"/api/{_API_VERSION}/moderation/*",
            f"/api/{_API_VERSION}/compliance/*",
            "/API/inference/*",  # test_auth_e2e.py's own generic smoke-test path -- not Module 35's real route
            f"/api/{_API_VERSION}/inference/*",  # Module 35, proxied by 13-api-services/app/routers/inference.py
            f"/api/{_API_VERSION}/audio/*",  # Module 34, proxied by 13-api-services/app/routers/audio.py
            "/raptor.v1.RaptorService/*",
        ],
    ),
    "raptor:fine-tuning:resource": _uris_from_env(
        "KEYCLOAK_FINETUNING_URIS",
        [
            "/API/finetune/*",
            f"/api/{_API_VERSION}/aiml/*",
            f"/api/{_API_VERSION}/training/*",
        ],
    ),
}


def wait_for_keycloak(retries: int, delay: int) -> None:
    url = f"{KC_URL}/realms/master"
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=5)
            if resp.status_code < 500:
                return
        except requests.RequestException:
            pass
        print(f"  Waiting for Keycloak ({attempt}/{retries})...")
        time.sleep(delay)
    raise RuntimeError(f"Keycloak not ready after {retries * delay}s")


def get_admin_token() -> str:
    resp = requests.post(
        f"{KC_URL}/realms/master/protocol/openid-connect/token",
        data={
            "grant_type": "password",
            "client_id": "admin-cli",
            "username": KC_ADMIN,
            "password": KC_PASS,
        },
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def get_client_uuid(token: str) -> str:
    resp = requests.get(
        f"{KC_URL}/admin/realms/{KC_REALM}/clients",
        headers={"Authorization": f"Bearer {token}"},
        params={"clientId": KC_CLIENT},
        timeout=10,
    )
    resp.raise_for_status()
    clients = resp.json()
    if not clients:
        raise RuntimeError(f"Client '{KC_CLIENT}' not found in realm '{KC_REALM}'")
    return clients[0]["id"]


def list_resources(token: str, client_uuid: str) -> list[dict[str, Any]]:
    resp = requests.get(
        f"{KC_URL}/admin/realms/{KC_REALM}/clients/{client_uuid}/authz/resource-server/resource",
        headers={"Authorization": f"Bearer {token}"},
        params={"max": 100},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


def update_resource(token: str, client_uuid: str, resource: dict[str, Any]) -> None:
    resp = requests.put(
        f"{KC_URL}/admin/realms/{KC_REALM}/clients/{client_uuid}"
        f"/authz/resource-server/resource/{resource['_id']}",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json=resource,
        timeout=10,
    )
    resp.raise_for_status()


# GD-5 / VIE01-250: Module 33 writes gdpr_consent_* onto Keycloak user
# attributes this realm's user-profile schema never declares. Keycloak 24+
# silently drops any attribute write it doesn't recognize unless the realm
# allows admin writes to unmanaged ones (README.md, "Unmanaged attributes");
# without it, Module 33 fails with a 500 the first time it tries to write a
# new user's consent defaults. This setting lives in its own REST
# sub-resource (GET/PUT .../users/profile), not the realm-import JSON the
# --import-realm flag consumes at container startup -- so a brand-new
# deployment needs it applied once by hand, same gap as the resource URIs
# above before this file existed. Folding it into the same startup sync
# removes that manual step.
DESIRED_UNMANAGED_ATTRIBUTE_POLICY = "ADMIN_EDIT"


def get_user_profile(token: str) -> dict[str, Any]:
    resp = requests.get(
        f"{KC_URL}/admin/realms/{KC_REALM}/users/profile",
        headers={"Authorization": f"Bearer {token}"},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


def update_user_profile(token: str, profile: dict[str, Any]) -> None:
    resp = requests.put(
        f"{KC_URL}/admin/realms/{KC_REALM}/users/profile",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json=profile,
        timeout=10,
    )
    resp.raise_for_status()


def sync_unmanaged_attribute_policy(token: str, apply: bool) -> bool:
    """Returns True if a change was needed (applied or not, per `apply`)."""
    profile = get_user_profile(token)
    current = profile.get("unmanagedAttributePolicy")
    if current == DESIRED_UNMANAGED_ATTRIBUTE_POLICY:
        print(f"  OK    users/profile.unmanagedAttributePolicy ({current})")
        return False

    print(f"  DIFF  users/profile.unmanagedAttributePolicy: "
          f"{current!r} -> {DESIRED_UNMANAGED_ATTRIBUTE_POLICY!r}")
    if apply:
        profile["unmanagedAttributePolicy"] = DESIRED_UNMANAGED_ATTRIBUTE_POLICY
        update_user_profile(token, profile)
        print("          → applied")
    return True


# Realm roles that must exist. The realm-import JSON only applies when the realm is first created,
# so an existing realm gets a role added after that here. Create-only: an existing role is left
# as it is, and a role is never deleted.
DESIRED_REALM_ROLES: dict[str, str] = {
    # BF05-8: Module 13 requires a2a-admin to register, update, delete or heartbeat a peer agent
    # (/a2a/agents/register, /a2a/agents/{id}, /a2a/agents/{id}/heartbeat).
    "a2a-admin": "Register and manage A2A peer agents, /a2a/agents/* writes "
                 "(Module 13 agent_protocol.py's require_a2a_admin)",
    # VIE01-430: training-admin lets Module 13's training proxy act on another branch_id's job
    # via target_branch_id (e.g. clearing a stuck job for an unreachable teammate).
    "training-admin": "VIE01-430 admin override: act on another branch_id's training job via "
                       "target_branch_id (Module 13 training.py's _is_training_admin)",
    # BF05-7 / VIE01-432: Module 13 requires model-admin to set the default model and to download
    # models/datasets (app/api/dependencies.py's require_model_admin).
    "model-admin": "Set the platform-wide default model and download models/datasets "
                   "(Module 13 app/api/dependencies.py's require_model_admin, BF05-7 / VIE01-432)",
    # Defined by the realm import since their tickets, but a realm created before then lacks them.
    "guardrail-admin": "Guardrail policy CRUD and system enable/disable, /guardrail/* (Module 13 "
                       "guardrail.py's _is_guardrail_admin; re-checked by Module 23 app/core/user_auth.py "
                       "from X-User-Authorization)",
    "gdpr-admin": "GD-1/GD-2/GD-4 admin: erasure-on-behalf-of, GDPR job retry (Module 13 gdpr.py's "
                  "_is_gdpr_admin)",
    "moderation-admin": "CM-5 / VIE01-408 admin review API: list/get/transition moderation flags "
                        "(Module 13 moderation.py's _is_moderation_admin)",
}


# Realm roles that specific built-in accounts must hold. The realm-import JSON only applies when
# the realm is first created, so an existing realm (e.g. one created before guardrail-admin was
# granted to dht_developer) gets them here, on every keycloak-api startup. Additive only: roles
# are never removed, so a manual grant elsewhere is never undone.
DESIRED_REALM_ROLE_GRANTS: dict[str, list[str]] = {
    # CF-3 / GRD-X2: Module 13 and Module 23 both require guardrail-admin for /guardrail/* admin
    # routes (policy CRUD, global enable/disable); the developer account needs it to use them.
    # BF05-8: a2a-admin for the A2A peer-registry write routes.
    # VIE01-430: training-admin lets Module 13's training proxy act on another branch_id's job
    # via target_branch_id (e.g. clearing a stuck job for an unreachable teammate).
    # BF05-7 / VIE01-432: model-admin for setting the default model and model/dataset downloads.
    # The developer account holds every admin role. It has no password until someone sets one
    # in Keycloak, so a host where nobody does cannot use it at all.
    "dht_developer": ["guardrail-admin", "a2a-admin", "training-admin", "model-admin", "gdpr-admin",
                      "moderation-admin"],
}


def _admin_get(token: str, path: str, params: dict[str, Any] | None = None) -> requests.Response:
    return requests.get(
        f"{KC_URL}/admin/realms/{KC_REALM}{path}",
        headers={"Authorization": f"Bearer {token}"},
        params=params,
        timeout=10,
    )


def find_user_id(token: str, username: str) -> str | None:
    resp = _admin_get(token, "/users", {"username": username, "exact": "true"})
    resp.raise_for_status()
    matches = [u for u in resp.json() if u.get("username") == username]
    return matches[0]["id"] if matches else None


def get_realm_role(token: str, role_name: str) -> dict[str, Any] | None:
    resp = _admin_get(token, f"/roles/{role_name}")
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def create_realm_role(token: str, name: str, description: str) -> None:
    resp = requests.post(
        f"{KC_URL}/admin/realms/{KC_REALM}/roles",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={"name": name, "description": description},
        timeout=10,
    )
    if resp.status_code == 409:  # created meanwhile (e.g. by a second keycloak-api replica)
        return
    resp.raise_for_status()


def sync_realm_roles(token: str, apply: bool) -> bool:
    """Create every role in DESIRED_REALM_ROLES that the realm lacks.
    Returns True if a change was needed (applied or not, per `apply`)."""
    changed = False
    for name, description in DESIRED_REALM_ROLES.items():
        if get_realm_role(token, name) is not None:
            print(f"  OK    roles/{name}")
            continue
        changed = True
        print(f"  DIFF  roles/{name}: missing, create it")
        if apply:
            create_realm_role(token, name, description)
            print("          → applied")
    return changed


def get_user_realm_roles(token: str, user_id: str) -> set[str]:
    resp = _admin_get(token, f"/users/{user_id}/role-mappings/realm")
    resp.raise_for_status()
    return {r.get("name") for r in resp.json()}


def add_user_realm_roles(token: str, user_id: str, roles: list[dict[str, Any]]) -> None:
    resp = requests.post(
        f"{KC_URL}/admin/realms/{KC_REALM}/users/{user_id}/role-mappings/realm",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json=roles,
        timeout=10,
    )
    resp.raise_for_status()


def sync_realm_role_grants(token: str, apply: bool) -> bool:
    """Ensure every user in DESIRED_REALM_ROLE_GRANTS holds its realm roles.
    Returns True if a change was needed (applied or not, per `apply`)."""
    changed = False
    for username, wanted in DESIRED_REALM_ROLE_GRANTS.items():
        user_id = find_user_id(token, username)
        if user_id is None:
            print(f"  SKIP  users/{username} realm roles — user not found in Keycloak")
            continue
        current = get_user_realm_roles(token, user_id)
        missing = [name for name in wanted if name not in current]
        if not missing:
            print(f"  OK    users/{username} realm roles ({', '.join(wanted)})")
            continue

        roles = []
        for name in missing:
            role = get_realm_role(token, name)
            if role is None:
                print(f"  SKIP  users/{username} realm role {name} — role not found in Keycloak")
                continue
            roles.append(role)
        if not roles:
            continue

        changed = True
        print(f"  DIFF  users/{username} realm roles: + {', '.join(r['name'] for r in roles)}")
        if apply:
            add_user_realm_roles(token, user_id, roles)
            print("          → applied")
    return changed


def sync(apply: bool, verbose: bool, retries: int, retry_delay: int) -> None:
    if not KC_PASS:
        print("ERROR: KEYCLOAK_ADMIN_PASSWORD is not set", file=sys.stderr)
        sys.exit(1)

    print(f"Connecting to {KC_URL} (realm={KC_REALM}, client={KC_CLIENT})")
    wait_for_keycloak(retries, retry_delay)
    token = get_admin_token()

    changes_needed = sync_unmanaged_attribute_policy(token, apply)
    # roles first, so a grant of a role created in this run finds it
    changes_needed = sync_realm_roles(token, apply) or changes_needed
    changes_needed = sync_realm_role_grants(token, apply) or changes_needed

    client_uuid = get_client_uuid(token)
    resources = list_resources(token, client_uuid)

    resource_by_name = {r["name"]: r for r in resources}

    for resource_name, desired_uris in DESIRED_RESOURCES.items():
        if resource_name not in resource_by_name:
            print(f"  SKIP  {resource_name} — not found in Keycloak")
            continue

        resource = resource_by_name[resource_name]
        current_uris = set(resource.get("uris", []))
        desired_set  = set(desired_uris)

        added   = desired_set - current_uris
        removed = current_uris - desired_set

        if not added and not removed:
            print(f"  OK    {resource_name}")
            if verbose:
                for uri in sorted(desired_set):
                    print(f"          {uri}")
            continue

        changes_needed = True
        print(f"  DIFF  {resource_name}")
        for uri in sorted(added):
            print(f"          + {uri}")
        for uri in sorted(removed):
            print(f"          - {uri}")

        if apply:
            resource["uris"] = sorted(desired_uris)
            update_resource(token, client_uuid, resource)
            print("          → applied")

    if not changes_needed:
        print("All resources are up to date.")
    elif not apply:
        print("\nDry-run complete. Run with --apply to apply changes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync Keycloak resource URIs")
    parser.add_argument("--apply",       action="store_true", help="Apply changes (default: dry-run)")
    parser.add_argument("--verbose",     action="store_true", help="Show all URIs even when unchanged")
    parser.add_argument("--retries",     type=int, default=12, help="Max attempts waiting for Keycloak (default: 12)")
    parser.add_argument("--retry-delay", type=int, default=10, help="Seconds between retries (default: 10)")
    args = parser.parse_args()
    sync(apply=args.apply, verbose=args.verbose, retries=args.retries, retry_delay=args.retry_delay)
