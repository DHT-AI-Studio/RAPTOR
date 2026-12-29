"""The rollback's rules, in one place: what happens to each user and each list.

docs/FLOW.md is the reference; each rule names its section there.
Every other module asks these functions instead of deciding on its own, so a later release
changes its rules here. What v0.5 records is read in app/subjects.py; how each store is
converted is in its own module.

Per record (§3) -- applied inside each store's module:
    on both, same          leave
    on both, different     v0.5's wins (v0.4 was read-only while v0.5 was live)
    only on v0.5           write
    only on v0.4           keep; listed when v0.5 recorded the deletion

Per user (§2): decide() for the data, disable_reason() for the v0.4 account.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from app.mapping import Mapping
from app.subjects import Subjects

_RUN_NOW: datetime | None = None


def start_clock() -> None:
    """One "now" for the whole run (rollback.py calls it first): 03 and 04 must agree on which
    assets are past their destroy date, though hours of other legs may run between them."""
    global _RUN_NOW
    _RUN_NOW = datetime.now(timezone.utc)


def run_now() -> datetime:
    if _RUN_NOW is None:
        start_clock()
    return _RUN_NOW

# what clearing a withdrawn purpose's store means on 0.4-163.3 (runbook §3.4); 34 / 35 have no v0.4 store
V04_WITHDRAWAL_STORES = ("module_26", "module_25", "module_22")


@dataclass(frozen=True)
class Decision:
    action: str                  # reverse | prohibited | blocked | unresolved
    target: str | None = None    # the v0.4 user this v0.5 user maps back to
    reason: str | None = None


def decide(user_id: str, mapping: Mapping, subjects: Subjects, allow_restricted: bool = False) -> Decision:
    """user_id is a v0.5 user; the decision maps it back to the v0.4 user it came from."""
    if user_id in subjects.erased:
        return Decision("prohibited", reason="erasure requested")
    target = mapping.source_for_target(user_id)
    if target is None:
        return Decision("unresolved", reason="no v0.4 user maps back to this v0.5 user")
    if user_id in subjects.restricted and not allow_restricted:
        return Decision("blocked", target, "processing restricted (GDPR Art. 18)")
    return Decision("reverse", target)


def disable_reason(v05: str, subjects: Subjects, on_v05: set[str]) -> str | None:
    """Why a v0.4 account must stay unusable, None when it may sign in (§2).

    v0.4 has no erased / restricted state, and an account v0.5 no longer has was removed there
    (how is not recorded): each is kept but disabled."""
    if v05 in subjects.erased:
        return "erased_on_v05"            # v0.4 may hold pre-cutover data until its erasure re-run
    if v05 in subjects.awaiting:
        return f"erasure_{subjects.awaiting[v05]}"
    if v05 in subjects.restricted:
        return "restricted"               # Art. 18: storage only, also under --allow-restricted
    if v05 not in on_v05:
        return "absent_on_v05"
    return None


# --- manual lists (§2, step 9 of §1): v0.4 ids, written as 0600 files beside the report

def identity_subs(mapping, subjects, allow_restricted: bool) -> list[str]:
    """Both subs of every reversed user: identity photos sit under either (see legs.objects).
    Not a user with a face withdrawal, finished or not: v0.5's withdrawal deletes only the ArcadeDB
    face layer, so the seed photo files are still in its lakeFS (a photo uploaded after a re-grant
    is held back with them -- privacy over completeness)."""
    return sorted({sub for u in set(mapping.pairs.values())
                   if (d := decide(u, mapping, subjects, allow_restricted)).action == "reverse"
                   and "module_25" not in subjects.unfinished.get(u, ())
                   and "module_25" not in subjects.withdrawn.get(u, ())
                   for sub in (d.target, u)})


def erasure_reruns(mapping, subjects) -> list[str]:
    """v0.4 ids of users erased on v0.5 who map back: v0.4 still holds their pre-cutover data, so
    the runbook re-runs their erasure on v0.4 (its own module 33) before v0.4 opens."""
    return sorted({t for u in subjects.erased if (t := mapping.source_for_target(u)) is not None})


def awaiting_erasures(mapping, subjects) -> list[tuple[str, str]]:
    """(v0.4 id, state) of users whose v0.5 erasure is deferred or unconfirmed: v0.4 cannot hold
    either state, so the runbook re-submits them on v0.4 once the hold ends / the user confirms."""
    return sorted((t, st) for u, st in subjects.awaiting.items()
                  if (t := mapping.source_for_target(u)) is not None)


def consent_withdrawals(mapping, subjects) -> list[tuple[str, str]]:
    """(v0.4 id, store) for each withdrawn purpose v0.4 holds a pre-cutover copy of -- finished
    or not, for every mapped user whatever the run decides for them."""
    out = {(t, st) for src in (subjects.withdrawn, subjects.unfinished) for u, stores in src.items()
           if (t := mapping.source_for_target(u)) is not None for st in stores if st in V04_WITHDRAWAL_STORES}
    return sorted(out)


def holds_and_restrictions(mapping, subjects) -> list[tuple[str, str]]:
    """(v0.4 id, hold | restricted): states v0.4 has no table for, so nothing there enforces them."""
    out = {(t, "hold") for u in subjects.held if (t := mapping.source_for_target(u)) is not None}
    out |= {(t, "restricted") for u in subjects.restricted if (t := mapping.source_for_target(u)) is not None}
    out |= {(t, f"objection:{p}") for u, p in subjects.objections if (t := mapping.source_for_target(u)) is not None}
    out |= {(t, f"ccpa:{k}") for u, k in subjects.ccpa if (t := mapping.source_for_target(u)) is not None}
    return sorted(out)


def held_back_withdrawals(mapping, subjects, allow_restricted: bool) -> list[tuple[str, str]]:
    """Unfinished withdrawals whose store the data step holds back for a user it reverses (26
    memvid, 25 face layer, 22 benchmark rows). 34 / 35 have no v0.4 store."""
    return sorted((d.target, st) for u, stores in subjects.unfinished.items()
                  if (d := decide(u, mapping, subjects, allow_restricted)).action == "reverse"
                  for st in stores if st in V04_WITHDRAWAL_STORES)
