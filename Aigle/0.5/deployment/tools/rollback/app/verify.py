"""Round-trip verification: what landed in v0.4 is what v0.5 held -- not "copied, so correct".

Every store gets a check, including the replayed ones (keycloak / lakeFS / memvid), whose schema
did not change: a replay that silently dropped or altered a file, a session-index entry or an
account is a failure here, not a pass. Each check re-queries v0.4 after the write and compares
against what the run planned to land.

The checks are read-only against v0.4 and never touch the v0.5 backup.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.replay_objects import same_content


@dataclass
class StoreCheck:
    store: str
    passed: bool
    detail: str
    configured: bool = True     # False when the store was not in the environment -- skipped, not failed
    empty: bool = False         # reached, but nothing to roll back: skipped, and no reason to fail the run


@dataclass
class VerifyReport:
    checks: list[StoreCheck] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        considered = [c for c in self.checks if c.configured]
        if not considered:            # every store had nothing to roll back: nothing failed either
            return bool(self.checks) and all(c.empty for c in self.checks)
        return all(c.passed for c in considered)

    @property
    def blocking(self) -> list[StoreCheck]:
        """Configured checks that failed: on a dry run, what the real run would fail on."""
        return [c for c in self.checks if c.configured and not c.passed]

    @property
    def nothing_to_roll_back(self) -> bool:
        return bool(self.checks) and all(c.empty for c in self.checks)

    def as_dict(self) -> dict[str, Any]:
        return {"all_passed": self.all_passed,
                "checks": [{"store": c.store, "passed": c.passed, "configured": c.configured, "detail": c.detail}
                           for c in self.checks]}


def check_arcade(plan_hashes: dict[str, dict[str, Any]], target_hashes: dict[str, dict[str, Any]],
                 plan_edges: dict[str, set[str]], target_edges: dict[str, set[str]]) -> StoreCheck:
    """24 ArcadeDB: every record and edge the run reversed is present in v0.4. Records are matched
    by key with the same digest; edges by reverse_personal_db.edge_id() (endpoints + discriminators).
    `plan_*` is what the run wrote; `target_*` is what v0.4 now holds (from
    reverse_personal_db.target_state). A record/edge the run wrote but v0.4 lacks, or whose digest
    moved, is a failure -- replaying is not assumed correct. An empty plan (nothing reversed) is
    skipped, not passed. Data v0.4 holds beyond the plan (an unexpected type, an edge the user
    deleted in v0.5) is reported in the detail, never a failure: the tool does not delete from a
    running v0.4, so no re-run could clear it -- failing on it would block the go/no-go on data
    outside the run's control."""
    if not any(plan_hashes.values()) and not any(plan_edges.values()):
        return StoreCheck("arcadedb_personal", False, "nothing reversed -- skipped", configured=False, empty=True)
    missing = sorted(f"{t}/{k}" for t, recs in plan_hashes.items() for k in recs
                     if k not in target_hashes.get(t, {}))
    altered = sorted(f"{t}/{k}" for t, recs in plan_hashes.items() for k in recs
                     if k in target_hashes.get(t, {}) and target_hashes[t][k] != recs[k])
    extra = sorted(t for t, recs in target_hashes.items() if recs and t not in plan_hashes)
    extra_records = sum(1 for t, recs in plan_hashes.items() for k in target_hashes.get(t, {}) if k not in recs)
    edge_missing = sorted(f"{e}/{x}" for e, xs in plan_edges.items() for x in xs
                          if x not in target_edges.get(e, set()))
    edge_extra = sorted(f"{e}/{x}" for e, xs in target_edges.items() for x in xs
                        if x not in plan_edges.get(e, set()))
    ok = not missing and not altered and not edge_missing
    return StoreCheck("arcadedb_personal", ok,
                      f"records={sum(len(r) for r in plan_hashes.values())} missing={len(missing)} "
                      f"digest_moved={len(altered)} extra_records={extra_records} unexpected_types={extra or 'none'} | "
                      f"edges={sum(len(x) for x in plan_edges.values())} edge_missing={len(edge_missing)} "
                      f"edge_unexpected={len(edge_extra)}")


def check_postgres(plan_pairs: dict[str, str], target_rows: dict[str, str]) -> StoreCheck:
    """03 PG: every row the run reversed is in v0.4 under its key with the same hash. `plan_pairs`
    is key -> row_hash the run wrote; `target_rows` is what v0.4 now holds. A row the run wrote but
    v0.4 lacks, or whose hash moved, is a failure. An empty plan is skipped, not passed."""
    if not plan_pairs:
        return StoreCheck("postgres", False, "nothing reversed -- skipped", configured=False, empty=True)
    missing = sorted(k for k in plan_pairs if k not in target_rows)
    changed = sorted(k for k in plan_pairs if k in target_rows and target_rows[k] != plan_pairs[k])
    ok = not missing and not changed
    return StoreCheck("postgres", ok,
                      f"rows={len(plan_pairs)} missing_in_v04={len(missing)} hash_moved={len(changed)}")


def check_keycloak(planned: dict[str, dict[str, Any]], target_current: dict[str, dict[str, Any]]) -> StoreCheck:
    """06 keycloak: every account the run replayed is in v0.4 and matches what was planned.
    `planned` is id -> comparable() the run intended; `target_current` is what v0.4 holds now.
    An account the run replayed but v0.4 lacks, or that differs, is a failure. An empty plan is
    skipped, not passed."""
    if not planned:
        return StoreCheck("keycloak_users", False, "nothing replayed -- skipped", configured=False, empty=True)
    missing = sorted(i for i in planned if i not in target_current)
    differ = sorted(i for i in planned if i in target_current and target_current[i] != planned[i])
    ok = not missing and not differ
    return StoreCheck("keycloak_users", ok,
                      f"accounts={len(planned)} missing_in_v04={len(missing)} differ={len(differ)}")


def check_memvid(plan_files: dict[str, dict[str, Any]], target_files: dict[str, str],
                 plan_sessions: dict[str, Any], target_sessions: set[str]) -> StoreCheck:
    """26 memvid: every file the run replayed is in v0.4 byte-identical (sha256), and every session
    index entry is listed. `plan_files` is rel -> {sha256,...}; `target_files` is rel -> sha256 in
    v0.4. A file dropped or altered, or a session not listed, is a failure -- schema did not change,
    but a silent drop is still caught here. An empty plan is skipped, not passed."""
    if not plan_files and not plan_sessions:
        return StoreCheck("memvid", False, "nothing replayed -- skipped", configured=False, empty=True)
    missing = sorted(rel for rel in plan_files if rel not in target_files)
    altered = sorted(rel for rel in plan_files
                     if rel in target_files and target_files[rel] != plan_files[rel]["sha256"])
    unlisted = sorted(sid for sid in plan_sessions if sid not in target_sessions)
    ok = not missing and not altered and not unlisted
    return StoreCheck("memvid", ok,
                      f"files={len(plan_files)} missing={len(missing)} altered={len(altered)} "
                      f"sessions_not_listed={len(unlisted)}")


def check_lakefs(plan_planned: dict[str, dict[str, Any]], target_planned: dict[str, dict[str, Any]],
                 refs_status: str, unresolved: list[str] | None = None) -> StoreCheck:
    """04 lakeFS: every object the run replayed is readable in v0.4 with the same content the
    write path accepted -- the comparison IS replay_objects.same_content(), re-queried, so a
    plan entry lakeFS gave no checksum is compared by size and the absence of md5 metadata,
    never against an ETag -- and the history was restored (commit ids unchanged). A missing or
    altered object, history not restored or grafted, or a planned path@version v0.4's lakeFS cannot
    resolve (`unresolved`: the bytes are there, the commit is not) is a failure. An empty plan is
    skipped, not passed."""
    if not plan_planned:
        return StoreCheck("lakefs_objects", False, "nothing replayed -- skipped", configured=False, empty=True)
    missing = sorted(k for k in plan_planned if k not in target_planned)
    changed = sorted(k for k in plan_planned
                     if k in target_planned and not same_content(target_planned[k], plan_planned[k]))
    history_ok = refs_status in ("restored", "grafted", "unchanged")
    unresolved = unresolved or []
    ok = not missing and not changed and history_ok and not unresolved
    return StoreCheck("lakefs_objects", ok,
                      f"objects={len(plan_planned)} missing={len(missing)} changed={len(changed)} "
                      f"history={refs_status} unresolved={len(unresolved)}")
