"""The identity mapping: which v0.4 user becomes which v0.5 user.

v0.5 has no tenant/workspace model yet -- a tenant is still one Keycloak user (`sub`), and its
personal database is user_<sub>. So the mapping is user -> user, written by the operator and approved
before the run:

    source_user_id,target_user_id
    0b6c...-v04-sub,7f21...-v05-sub

Nothing is migrated for a user who is not in the file: a v0.4 user with data but no row is reported as
unresolved and stopped.

A user decided not to move (test accounts, an account deleted from Keycloak) is listed with an empty
target and a note saying why. The note is required, and the file then has a third column:

    source_user_id,target_user_id,note
    my_test,,test data

Every store leaves such a user's data out, counted as `by_decision`. The user is no longer unresolved,
so a full run can succeed, and the report lists every exclusion with its note. A user missing from the
file still stops the run.

The file is refused as a whole when it could broaden access:
- one source listed twice, or two sources mapped to one target (their data would land in one tenant);
- two ids that give the same database name (Module 25 maps every character outside [A-Za-z0-9_] to
  `_`, so `a-b` and `a_b` share user_a_b);
- an id with characters a Keycloak `sub` never has.
"""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADER = ["source_user_id", "target_user_id"]
HEADER_NOTE = [*HEADER, "note"]
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,254}$")


def db_name_for(user_id: str) -> str:
    """Module 25's per-user database name (arcadedb_client.db_name_for), repeated here so the tool
    does not import a service package."""
    s = re.sub(r"[^A-Za-z0-9_]", "_", (user_id or "").strip())
    s = s.strip("_") or "anon"
    return f"user_{s}"


class MappingError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Mapping:
    pairs: dict[str, str]        # source user id -> target user id (a pilot's users only, after restrict())
    sha256: str                  # of the file, recorded in every report
    everyone: dict[str, str] | None = None   # the whole file, kept by restrict()
    excluded: dict[str, str] = field(default_factory=dict)   # source user id -> why it does not move

    def target(self, source_user_id: str) -> str | None:
        return self.pairs.get(source_user_id)

    def actor_target(self, source_user_id: str) -> str | None:
        """The v0.5 id of an account a record refers to (who acted on it), from the whole mapping: a pilot
        chooses whose records move, not how references to other accounts are rewritten."""
        return (self.everyone or self.pairs).get(source_user_id)

    def source_for_db(self) -> dict[str, str]:
        """Source database name -> source user id."""
        return {db_name_for(s): s for s in self.pairs}

    def outside_run(self) -> set[str]:
        """Source users the file maps that a pilot (restrict()) does not take: decided, just not in this run."""
        return set(self.everyone or {}) - set(self.pairs)

    def excluded_db_names(self) -> dict[str, str]:
        """Source database name -> source user id, for the users left out by decision."""
        return {db_name_for(s): s for s in self.excluded}

    def restrict(self, sources: list[str]) -> Mapping:
        left_out = [s for s in sources if s in self.excluded]
        if left_out:
            raise MappingError([f"--users lists ids the mapping leaves out by decision: {left_out}"])
        missing = [s for s in sources if s not in self.pairs]
        if missing:
            raise MappingError([f"--users lists ids that are not in the mapping: {missing}"])
        return Mapping({s: self.pairs[s] for s in sources}, self.sha256, self.everyone or self.pairs, self.excluded)


def parse(text: str) -> dict[str, str]:
    return parse_file(text)[0]


def parse_file(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """(source -> target, source -> note for the users left out by decision)."""
    rows = [r for r in csv.reader(line for line in text.splitlines() if line.strip() and not line.startswith("#"))]
    header = [c.strip() for c in rows[0]] if rows else []
    if header not in (HEADER, HEADER_NOTE):
        raise MappingError([f"the first line must be exactly {','.join(HEADER)} or {','.join(HEADER_NOTE)}"])
    problems: list[str] = []
    pairs: dict[str, str] = {}
    excluded: dict[str, str] = {}
    by_target: dict[str, str] = {}
    src_db: dict[str, str] = {}
    dst_db: dict[str, str] = {}
    for n, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            problems.append(f"line {n}: expected {len(header)} columns, got {len(row)}")
            continue
        src, dst = row[0].strip(), row[1].strip()
        note = row[2].strip() if len(row) > 2 else ""
        if not _ID.match(src):
            problems.append(f"line {n}: not a valid user id: {[src]}")
            continue
        if src in pairs or src in excluded:
            problems.append(f"line {n}: source {src} is listed more than once")
            continue
        if not dst:                                    # left out by decision
            if not note:
                problems.append(f"line {n}: {src} has no target -- a user left out needs a note saying why")
                continue
            other = src_db.get(db_name_for(src))
            if other is not None:
                problems.append(f"line {n}: source {src} and {other} share the database name {db_name_for(src)}")
            src_db.setdefault(db_name_for(src), src)
            excluded[src] = note
            continue
        if not _ID.match(dst):
            problems.append(f"line {n}: not a valid user id: {[dst]}")
            continue
        if dst in by_target:
            problems.append(f"line {n}: target {dst} is already the target of {by_target[dst]} -- "
                            "two users' data would share one tenant")
            continue
        for value, seen, side in ((src, src_db, "source"), (dst, dst_db, "target")):
            other = seen.get(db_name_for(value))
            if other is not None:
                problems.append(f"line {n}: {side} {value} and {other} share the database name {db_name_for(value)}")
        src_db.setdefault(db_name_for(src), src)
        dst_db.setdefault(db_name_for(dst), dst)
        pairs[src] = dst
        by_target[dst] = src
    if problems:
        raise MappingError(problems)
    return pairs, excluded


def load(path: Path) -> Mapping:
    raw = path.read_bytes()
    pairs, excluded = parse_file(raw.decode("utf-8-sig"))
    return Mapping(pairs, hashlib.sha256(raw).hexdigest(), excluded=excluded)
