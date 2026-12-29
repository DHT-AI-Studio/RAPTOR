"""The identity mapping for rollback: which v0.5 user maps back to which v0.4 user.

Same CSV the forward tool reads and approves -- `source_user_id` (v0.4) , `target_user_id`
(v0.5) -- but this tool uses it in REVERSE: a v0.5 record is converted by looking up the v0.4
user it came from (`source_for_target`). The file is the operator's approved decision, so the
same refusals apply: a file that could broaden access (one source twice, two sources onto one
target, ids that collide into one database name) is rejected whole.

    source_user_id,target_user_id
    0b6c...-v04-sub,7f21...-v05-sub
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
    pairs: dict[str, str]        # v0.4 user id -> v0.5 user id (as approved in the file)
    sha256: str                  # of the file, recorded in every report
    excluded: dict[str, str] = field(default_factory=dict)   # v0.4 id -> why the file left it out

    def __post_init__(self) -> None:
        # source_for_target sits on the per-row path of every leg -- an O(rows x users) scan
        # hung the 03 leg on big deployments. parse_file already refuses two sources onto one
        # target, so the inverse index is unambiguous.
        object.__setattr__(self, "_by_target", {tgt: src for src, tgt in self.pairs.items()})

    def source_for_target(self, target_user_id: str) -> str | None:
        """The v0.4 user a v0.5 record came from. The file refuses two sources onto one target, so
        this is at most one."""
        return self._by_target.get(target_user_id)


def parse(text: str) -> dict[str, str]:
    return parse_file(text)[0]


def parse_file(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """(v0.4 -> v0.5, v0.4 -> note for the users the file leaves out). The same refusals as the
    forward tool: a file that could broaden access is rejected whole."""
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
        if not dst:                                    # left out by decision -- nothing to roll back for it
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


def identity(user_ids: list[str]) -> Mapping:
    """Every v0.5 user maps back to the same id (a v0.4 provisioned from this v0.5). Built as the
    CSV it stands for, so the file's refusals apply; its sha256 is that text's."""
    text = "\n".join([",".join(HEADER), *(f"{u},{u}" for u in sorted(set(user_ids)))]) + "\n"
    pairs, excluded = parse_file(text)
    return Mapping(pairs, "identity:" + hashlib.sha256(text.encode()).hexdigest(), excluded)


def load(path: Path) -> Mapping:
    raw = path.read_bytes()
    pairs, excluded = parse_file(raw.decode("utf-8-sig"))
    return Mapping(pairs, hashlib.sha256(raw).hexdigest(), excluded)
