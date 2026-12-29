"""A scrubbed rehearsal dataset: synthetic v0.4 data in the shape of production, no real content.

Builds, in a rehearsal environment, every case the migration has to get right -- an expired source,
an entity only an expired source mentions, a foreign branch_id, a record without its key, duplicate and
multi-label edges, hostile strings, an erased user, a restricted user, an unmapped user, rows past
retention, an export with download links, an actor nobody mapped, open and released legal holds, moderation flags
under both retention policies -- and returns the mapping for it.

Guards, so it can never write into real data:
- ArcadeDB: it only creates new databases named user_rh<tag>_src_*, and refuses if one exists;
- PostgreSQL: it only creates new databases named privacy_compliance / personal_db / benchmark /
  guardrails, each with <suffix>, and refuses an empty suffix.
The source databases get Module 25's own schema through POST /internal/db/init, like v0.4's do.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg
import httpx

from app.arcade import Arcade, ident
from app.config import KeycloakEndpoint, PgEndpoint
from app.mapping import db_name_for
from app.personal_db import Provision

MODULES = Path(__file__).resolve().parents[3] / "modules"
INIT_SQL = MODULES / "03-database" / "init" / "postgresql"
PG_SECTIONS = {"privacy_compliance": ["002_gdpr.sql", "003_gdpr_export.sql", "004_gdpr_retention.sql",
                                      "005_gdpr_dsar.sql", "006_gdpr_consent.sql", "007_gdpr_access_log.sql",
                                      "008_gdpr_rights.sql", "010_gdpr_legal_hold.sql"],
               "personal_db": ["001_init.sql"],
               "benchmark": ["001_init.sql", "006_gdpr_consent.sql"],
               "guardrails": []}          # Module 23 creates its tables itself: guardrails_ddl()


def _string_constants(path: Path) -> dict[str, str]:
    """Module-level `NAME = "..."` string constants of a Python file, read without importing it."""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            out[node.targets[0].id] = node.value.value
    return out


def guardrails_ddl() -> str:
    """Module 23's own startup DDL (moderation_flags, audit_events, ...), taken from the checkout so the
    rehearsal tables are the real ones. Read as text, not imported: Module 23 and raptor_audit need
    packages this tool doesn't have. DDL is the concatenation of string constants schema.py defines."""
    schema = MODULES / "23-guardrail-service" / "app" / "db" / "schema.py"
    names = {**_string_constants(MODULES / "common" / "raptor_audit" / "postgres.py"), **_string_constants(schema)}
    ddl = next(n.value for n in ast.parse(schema.read_text(encoding="utf-8")).body
               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "DDL")
    parts = []
    while isinstance(ddl, ast.BinOp):                     # a + b + c parses as ((a + b) + c)
        parts.insert(0, ddl.right)
        ddl = ddl.left
    parts.insert(0, ddl)
    return "".join(names[p.id] for p in parts)
HOSTILE = "quote ' \" ; COMMIT; -- /* */ \\ 換行\n中文 男主角 🎬 $x :p #1:0"
SOURCE_EXPIRY_DDL = (
    "CREATE DOCUMENT TYPE SourceExpiry IF NOT EXISTS",
    "CREATE PROPERTY SourceExpiry.version_id IF NOT EXISTS STRING",
    "CREATE PROPERTY SourceExpiry.branch_id IF NOT EXISTS STRING",
    "CREATE PROPERTY SourceExpiry.expires_at IF NOT EXISTS LONG",
    "CREATE PROPERTY SourceExpiry.state IF NOT EXISTS STRING",
    "CREATE PROPERTY SourceExpiry.updated_at IF NOT EXISTS LONG",
    "CREATE INDEX IF NOT EXISTS ON SourceExpiry (version_id) UNIQUE",
)


@dataclass(frozen=True)
class Users:
    tag: str

    def src(self, name: str) -> str:
        return f"rh{self.tag}-src-{name}"

    def dst(self, name: str) -> str:
        return f"rh{self.tag}-dst-{name}"

    @property
    def source_prefix(self) -> str:
        return f"user_rh{self.tag}_src_"

    def mapping_csv(self) -> str:
        rows = [("alice", "alice"), ("bob", "bob"), ("carol", "carol"), ("dave", "dave")]
        return "source_user_id,target_user_id\n" + "".join(f"{self.src(a)},{self.dst(b)}\n" for a, b in rows)


def _vec(rng: random.Random, n: int) -> list[float]:
    return [rng.randrange(-128, 128) / 256 for _ in range(n)]


def init_sections(text: str, database: str) -> str:
    """The part of an init SQL file that runs in `database` (after its \\connect line)."""
    out, current = [], None
    for line in text.splitlines():
        m = re.match(r"^\\connect\s+(\w+)", line)
        if m:
            current = m.group(1)
            continue
        if line.startswith("\\") or current != database:
            continue
        out.append(line)
    return "\n".join(out)


def _check_suffix(pg: PgEndpoint) -> None:
    if not re.fullmatch(r"_[a-z0-9_]{1,30}", pg.db_suffix):
        raise ValueError("a rehearsal needs a PG database suffix like _rh1src; it never touches the real databases")


async def create_pg_databases(pg: PgEndpoint, init_dir: Path = INIT_SQL) -> None:
    _check_suffix(pg)
    admin = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password, database="postgres")
    try:
        for name, files in PG_SECTIONS.items():
            db = pg.database(name)
            if await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", db):
                raise ValueError(f"{db} already exists")
            await admin.execute(f'CREATE DATABASE "{db}"')
            conn = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password, database=db)
            try:
                for f in files:
                    sql = init_sections((init_dir / f).read_text(encoding="utf-8"), name)
                    if sql.strip():
                        await conn.execute(sql)
                if name == "guardrails":
                    await conn.execute(guardrails_ddl())
            finally:
                await conn.close()
    finally:
        await admin.close()


async def drop_pg_databases(pg: PgEndpoint) -> None:
    _check_suffix(pg)
    admin = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password, database="postgres")
    try:
        for name in PG_SECTIONS:
            await admin.execute(f'DROP DATABASE IF EXISTS "{pg.database(name)}" WITH (FORCE)')
    finally:
        await admin.close()


async def drop_arcade(client: Arcade, tag: str) -> None:
    if not re.fullmatch(r"[a-z0-9]{1,16}", tag):
        raise ValueError("a rehearsal tag is lowercase letters and digits")
    for db in await client.list_databases():
        if db.startswith(f"user_rh{tag}_"):
            await client._post("/api/v1/server", {"command": f"drop database {db}"})


async def seed_arcade(client: Arcade, provision: Provision, users: Users, now: datetime) -> dict[str, Any]:
    """Source databases for alice (every case), bob (small), carol (erased), dave (restricted),
    erin (unmapped)."""
    existing = [d for d in await client.list_databases() if d.startswith(users.source_prefix)]
    if existing:
        raise ValueError(f"rehearsal databases already exist: {existing}")
    rng = random.Random(512)
    for name in ("alice", "bob", "carol", "dave", "erin"):
        await provision(users.src(name))
        db = db_name_for(users.src(name))
        for stmt in SOURCE_EXPIRY_DDL:
            await client.command(db, stmt)
    await _seed_alice(client, users, rng, now)
    for name in ("bob", "carol", "dave", "erin"):
        await _seed_small(client, users, name, rng)
    return {"source_prefix": users.source_prefix}


async def _ins(client: Arcade, db: str, t: str, doc: dict[str, Any]) -> None:
    await client.command(db, f"INSERT INTO {ident(t)} CONTENT :c", {"c": doc})


async def _edge(client: Arcade, db: str, e: str, ot: str, ok: tuple[str, str], it: str, ik: tuple[str, str],
                props: dict[str, Any] | None = None) -> None:
    await client.command(db, f"CREATE EDGE {ident(e)} FROM (SELECT FROM {ident(ot)} WHERE {ident(ok[0])} = :o) "  # nosec B608 -- names pass ident()
                             f"TO (SELECT FROM {ident(it)} WHERE {ident(ik[0])} = :i) CONTENT :p",
                         {"o": ok[1], "i": ik[1], "p": props or {}})


async def _seed_alice(client: Arcade, users: Users, rng: random.Random, now: datetime) -> None:
    db, me = db_name_for(users.src("alice")), users.src("alice")
    ms = int(now.timestamp() * 1000)
    A, B, C = "v" + "a" * 63, "v" + "b" * 63, "v" + "c" * 63           # live, expired, archived
    for v, status, kind in ((A, "active", "videos"), (B, "active", "documents"), (C, "archived", "documents")):
        await _ins(client, db, "Source", {"version_id": v, "status": status, "media_type": kind,
                                          "filename": f"{v[:4]}.bin", "asset_path": f"{kind}/{v[:6]}",
                                          "embedding": _vec(rng, 1024)})
    await _ins(client, db, "SourceExpiry", {"version_id": A, "branch_id": me, "expires_at": ms + 86_400_000,
                                            "state": "pending", "updated_at": ms})
    await _ins(client, db, "SourceExpiry", {"version_id": B, "branch_id": me, "expires_at": ms - 1000,
                                            "state": "pending", "updated_at": ms})
    chunks = [("ca1", A), ("ca2", A), ("ca3", A), ("cb1", B), ("cb2", B), ("cc1", C)]
    for i, (cid, v) in enumerate(chunks):
        await _ins(client, db, "Chunk", {"chunk_id": cid, "version_id": v, "type": "documents", "chunk_index": i,
                                         "status": "archived" if v == C else "active", "text": f"{HOSTILE} #{i}",
                                         "embedding": _vec(rng, 1024), "upload_time": "2026-09-01T10:00:00"})
        await _edge(client, db, "HAS_CHUNK", "Source", ("version_id", v), "Chunk", ("chunk_id", cid))
    await _ins(client, db, "Chunk", {"type": "documents", "text": "a chunk without its id"})       # no_key
    for eid in ("e1", "e2", "e3"):
        await _ins(client, db, "Entity", {"entity_id": eid, "name": f"name {eid} {HOSTILE}", "type": "PERSON"})
    for cid, eid in (("ca1", "e1"), ("cb1", "e1"), ("cb1", "e2"), ("ca2", "e3")):
        await _edge(client, db, "MENTIONS", "Chunk", ("chunk_id", cid), "Entity", ("entity_id", eid), {"modality": "text"})
    await _edge(client, db, "MENTIONED_IN", "Entity", ("entity_id", "e3"), "Source", ("version_id", A))
    for label in ("works_with", "knows"):                               # two RELATIONs between one pair
        await _edge(client, db, "RELATION", "Entity", ("entity_id", "e1"), "Entity", ("entity_id", "e3"),
                    {"relation": label, "confidence": 0.75, "source_version_id": A})
    await _edge(client, db, "RELATION", "Entity", ("entity_id", "e1"), "Entity", ("entity_id", "e2"),
                {"relation": "met", "confidence": 0.5, "source_version_id": B})          # expired
    for _ in range(2):                                                  # identical twice -> duplicate
        await _edge(client, db, "CO_OCCURS_WITH", "Entity", ("entity_id", "e1"), "Entity", ("entity_id", "e3"),
                    {"weight": 2})
    for fid, v, cid in (("f1", A, "ca1"), ("f2", B, "cb1")):
        await _ins(client, db, "TemporalFact", {"fact_id": fid, "source_version_id": v, "entity_id": "e1",
                                                "time_start": "2011", "time_end": "null",   # pre-TMP-3 strings
                                                "s_lo": 1_700_000_000_000, "status": "active",
                                                "source_sentence": HOSTILE})
        await _edge(client, db, "HAS_TEMPORAL_FACT", "Entity", ("entity_id", "e1"), "TemporalFact", ("fact_id", fid))
        await _edge(client, db, "OBSERVED_IN", "TemporalFact", ("fact_id", fid), "Chunk", ("chunk_id", cid))
    for jk, v, branch in (("j1", A, me), ("j2", B, me), ("j3", A, "someone-else")):
        await _ins(client, db, "TemporalJob", {"job_key": jk, "branch_id": branch, "source_version_id": v,
                                               "status": "complete", "segments_total": 1, "model": "m",
                                               "extractor_version": "1.1.1", "created_at": ms})
        await _ins(client, db, "TemporalJobSegment", {"segment_key": f"{jk}:s1", "job_key": jk, "chunk_id": "ca1",
                                                      "seq": 0, "status": "done", "reply": "{\"facts\": []}"})
    await _ins(client, db, "TemporalReasoning", {"source_version_id": A, "reasoning": "r"})
    await _ins(client, db, "TemporalCandidate", {"candidate_id": "k1", "source_version_id": B, "source_sentence": "s"})
    # faces: A is the live video, B's faces go with it
    for tid, v, gid in (("t1", A, "g1"), ("t2", A, "g1"), ("t3", B, "g2")):
        await _ins(client, db, "FaceTrace", {"trace_id": tid, "version_id": v, "start_sec": 1.5, "end_sec": 3.0,
                                             "embedding": _vec(rng, 512)})
        await _ins(client, db, "Face", {"face_id": f"k{tid}", "version_id": v, "kind": "representative",
                                        "quality": 0.5, "image_path": f"videos/{v[:6]}/face_{tid}.jpg",
                                        "bbox": [1.0, 2.0, 30.0, 40.0]})
        await _edge(client, db, "HAS_KEY_FACE", "FaceTrace", ("trace_id", tid), "Face", ("face_id", f"k{tid}"))
        await _edge(client, db, "TRACE_IN_SOURCE", "FaceTrace", ("trace_id", tid), "Source", ("version_id", v))
    for gid, v in (("g1", A), ("g2", B)):
        await _ins(client, db, "FaceGroup", {"group_id": gid, "version_id": v, "embedding": _vec(rng, 512)})
    for tid, gid in (("t1", "g1"), ("t2", "g1"), ("t3", "g2")):
        await _edge(client, db, "TRACE_IN_GROUP", "FaceTrace", ("trace_id", tid), "FaceGroup", ("group_id", gid))
    await _ins(client, db, "Face", {"face_id": "seed1", "kind": "seed", "identity_id": "i1",
                                    "embedding": _vec(rng, 512), "image_path": "profile/seed1.jpg"})
    for iid, status, name in (("i1", "active", "男主角"), ("i2", "merged", "1"), ("i3", "pending", "")):
        await _ins(client, db, "Identity", {"identity_id": iid, "name": name, "identity_status": status,
                                            "aliases": {"en": "Lead", "zh-TW": "男主角"}, "source": "manual",
                                            "created_at": "2026-10-01T00:00:00Z"})
    await _edge(client, db, "GROUP_OF_IDENTITY", "FaceGroup", ("group_id", "g1"), "Identity", ("identity_id", "i1"),
                {"score": 0.81, "auto": False, "created_at": "2026-10-02T00:00:00Z"})
    await _edge(client, db, "GROUP_OF_IDENTITY", "FaceGroup", ("group_id", "g2"), "Identity", ("identity_id", "i3"),
                {"score": None, "auto": True})
    await _edge(client, db, "HAS_PROFILE_FACE", "Identity", ("identity_id", "i1"), "Face", ("face_id", "kt1"))
    await _edge(client, db, "HAS_PROFILE_FACE", "Identity", ("identity_id", "i3"), "Face", ("face_id", "kt3"))
    await _ins(client, db, "IdentityHistory", {"history_id": "h1", "operation": "merge", "history_state": "applied",
                                               "before_snapshot_json": "{\"identities\": {}}",
                                               "after_snapshot_json": "{}", "undo_deadline": "2026-10-03T00:00:00Z",
                                               "created_at": "2026-10-02T00:00:00Z"})


async def _seed_small(client: Arcade, users: Users, name: str, rng: random.Random) -> None:
    db = db_name_for(users.src(name))
    v = "v" + name[0] * 63
    await _ins(client, db, "Source", {"version_id": v, "status": "active", "media_type": "documents"})
    for i in range(7):
        await _ins(client, db, "Chunk", {"chunk_id": f"{name}-{i:02d}", "version_id": v, "text": f"{name} {i}",
                                         "embedding": _vec(rng, 1024)})
        await _edge(client, db, "HAS_CHUNK", "Source", ("version_id", v), "Chunk", ("chunk_id", f"{name}-{i:02d}"))


async def seed_pg(pg: PgEndpoint, users: Users, now: datetime) -> None:
    """Rows for every owner case in privacy_compliance<suffix> and personal_db<suffix>."""
    a, b, c, d, e = (users.src(n) for n in ("alice", "bob", "carol", "dave", "erin"))
    pc = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                               database=pg.database("privacy_compliance"))
    try:
        for user, purpose, action in ((a, "face_detection", "grant"), (c, "memory", "grant"), (c, "memory", "withdraw"),
                                      (d, "memory", "grant"), (e, "memory", "grant")):
            await pc.execute("INSERT INTO gdpr_consent_history (user_id, purpose, action, timestamp, ip_hash, source) "
                             "VALUES ($1, $2, $3, $4, $5, 'user')", user, purpose, action, now - timedelta(days=3),
                             "0" * 64)
        await pc.execute("INSERT INTO gdpr_erasure_jobs (user_id, requested_by, status, type, notes, completed_at) "
                         "VALUES ($1, 'admin-unmapped', 'completed', 'erasure', $2, $3)", c, HOSTILE, now)
        await pc.execute("INSERT INTO gdpr_erasure_jobs (user_id, requested_by, status, type, download_urls) "
                         "VALUES ($1, $1, 'completed', 'export', $2)", a,
                         '["https://s3.example/raptor-gdpr-exports/x?X-Amz-Signature=secret"]')
        for user, age in ((a, 2), (a, 400), (None, 1), (c, 5)):
            await pc.execute("INSERT INTO gdpr_access_log (user_id, accessor_id, endpoint, method, timestamp) "
                             "VALUES ($1, $2, '/api/0.4/identity', 'GET', $3)", user, user or b, now - timedelta(days=age))
        await pc.execute("INSERT INTO gdpr_restriction_log (user_id, reason) VALUES ($1, 'Art. 18 request')", d)
        await pc.execute("INSERT INTO gdpr_restriction_log (user_id, restricted_at, lifted_at) VALUES ($1, $2, $3)",
                         b, now - timedelta(days=9), now - timedelta(days=8))
        await pc.execute("INSERT INTO gdpr_objection_log (user_id, processing_purpose) VALUES ($1, 'profiling')", a)
        # PRIV-X4: an open hold and a released one; both are legal records
        await pc.execute("INSERT INTO gdpr_legal_holds (user_id, reason, authority, hold_until) VALUES ($1, $2, 'court', $3)",
                         a, HOSTILE, (now + timedelta(days=180)).date())
        await pc.execute("INSERT INTO gdpr_legal_holds (user_id, reason, authority, hold_until, released_at) "
                         "VALUES ($1, 'audit', 'dpo', $2, $3)", b, (now - timedelta(days=10)).date(), now - timedelta(days=9))
    finally:
        await pc.close()
    gr = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                               database=pg.database("guardrails"))
    try:
        # CM-5: one flag per retention/owner case; the first points at a v0.4 audit event
        event = await gr.fetchval(
            "INSERT INTO audit_events (event_id, timestamp, source_module, source_service, event_type, outcome) "
            "VALUES (gen_random_uuid(), $1, 23, 'guardrail', 'moderation.flagged', 'flag') RETURNING event_id", now)
        for owner, status, age, ev in ((a, "flagged", 10, event), (a, "cleared", 100, None), (b, "removed", 1000, None),
                                       (c, "flagged", 1, None), (d, "flagged", 1, None)):
            await gr.execute("INSERT INTO moderation_flags (branch_id, version_id, asset_path, category, model, status, "
                             "event_id, created_at) VALUES ($1, 'v1', $2, 'sexual', 'shieldgemma-2', $3, $4, $5)",
                             owner, f"{owner}/images/x.jpg", status, ev, now - timedelta(days=age))
    finally:
        await gr.close()
    pd = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                               database=pg.database("personal_db"))
    try:
        for user, db in ((c, db_name_for(c)), (a, db_name_for(a))):
            await pd.execute("INSERT INTO personal_db_audit (user_id, database, action, record_counts) "
                             "VALUES ($1, $2, 'delete', '{\"chunks\": 3}')", user, db)
        from app.postgres import _event_id
        for user, path, ver in ((a, "documents/x", "v1"), (a, "documents/y", "v2"), (b, "documents/z", "v3"),
                                (c, "documents/c", "v4"), (d, "documents/d", "v5"), (e, "documents/e", "v6")):
            await pd.execute("INSERT INTO personal_index_events (event_id, user_id, asset_path, version_id, "
                             "source_module) VALUES ($1, $2, $3, $4, '12-document')",
                             _event_id({"asset_path": path, "version_id": ver}, user), user, path, ver)
    finally:
        await pd.close()
    bm = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                               database=pg.database("benchmark"))
    try:
        schemas = {}
        for name, owner in (("alice", a), ("shared", None), ("carol", c), ("erin", e)):
            schemas[name] = await bm.fetchval(
                "INSERT INTO benchmark_schemas (name, pipeline, definition, owner_id) VALUES ($1, 'search', $2, $3) "
                "RETURNING id", f"schema {name}", '{"cases": [{"input": "' + name + '"}]}', owner)
        for owner, schema, age in ((a, "alice", 1), (a, "shared", 2), (a, "erin", 3), (a, "alice", 100),
                                   (c, "alice", 1), (d, "shared", 1), (b, "carol", 1), (b, "alice", 1), (None, "shared", 1)):
            await bm.execute("INSERT INTO benchmark_runs (schema_id, status, aggregate_score, branch_id, created_at) "
                             "VALUES ($1, 'completed', 0.5, $2, $3)", schemas[schema], owner, now - timedelta(days=age))
    finally:
        await bm.close()


# ── Keycloak ──────────────────────────────────────────────────────────────────
REALM_ROLES = ("user", "admin")
GATEWAY_ROLES = ("reader",)


def password_credential(password: str, created_ms: int, iterations: int = 27500) -> dict[str, Any]:
    """A pbkdf2-sha512 password credential the way a kc.sh export writes it."""
    salt = hashlib.sha256(password.encode()).digest()[:16]       # deterministic: rehearsals compare runs
    value = hashlib.pbkdf2_hmac("sha512", password.encode(), salt, iterations, dklen=64)
    return {"type": "password", "createdDate": created_ms,
            "secretData": json.dumps({"value": base64.b64encode(value).decode(), "salt": base64.b64encode(salt).decode(),
                                      "additionalParameters": {}}),
            "credentialData": json.dumps({"hashIterations": iterations, "algorithm": "pbkdf2-sha512",
                                          "additionalParameters": {}})}


def keycloak_export(users: Users, realm: str) -> dict[str, Any]:
    """A kc.sh export of the rehearsal realm: every user case, passwords "pw-<name>"."""
    def user(name: str, **extra: Any) -> dict[str, Any]:
        base = {"id": users.src(name), "username": f"rh-{name}", "email": f"{name}@example.invalid",
                "enabled": True, "emailVerified": True, "firstName": name.title(), "lastName": "Rehearsal",
                "createdTimestamp": 1_760_000_000_000, "attributes": {"gdpr_consent_memory": ["true"]},
                "credentials": [password_credential(f"pw-{name}", 1_760_000_000_001)],
                "realmRoles": ["user"], "requiredActions": [], "groups": []}
        base.update(extra)
        return base
    return {"realm": realm, "users": [
        user("alice", attributes={"gdpr_consent_memory": ["true"], "gdpr_consent_face_detection": ["false"],
                                  "locale": ["zh-TW"]},
             realmRoles=["user", "ghost-admin"], groups=["/staff", "/ghost-group"],
             clientRoles={"raptor-gateway": ["reader", "ghost-role"], "ghost-client": ["anything"]},
             clientConsents=[{"clientId": "raptor-gateway", "grantedClientScopes": ["profile"]}],
             federatedIdentities=[{"identityProvider": "google", "userId": "g-1", "userName": "alice"}]),
        user("bob", requiredActions=["UPDATE_PASSWORD"]),
        user("carol"), user("dave"), user("erin"),
        {"id": users.src("svc"), "username": "service-account-raptor-gateway", "enabled": True,
         "serviceAccountClientId": "raptor-gateway", "realmRoles": ["admin"], "createdTimestamp": 1_760_000_000_000},
    ]}


def _check_realm(realm: str) -> None:
    if not re.fullmatch(r"rh[a-z0-9]{1,16}", realm):
        raise ValueError("a rehearsal realm is named rh<tag>; it never touches a real realm")


async def _admin_headers(http: httpx.AsyncClient, ep: KeycloakEndpoint) -> dict[str, str]:
    r = await http.post(f"{ep.url}/realms/{ep.admin_realm}/protocol/openid-connect/token",
                        data={"grant_type": "password", "client_id": ep.admin_client, "username": ep.admin_user,
                              "password": ep.admin_password})
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


async def create_realm(ep: KeycloakEndpoint) -> None:
    """The v0.5 side: roles user/admin, client raptor-gateway (role reader), a public client `probe` for
    password sign-in checks, group /staff, and unmanaged attributes editable by admins (as Module 06)."""
    _check_realm(ep.realm)
    async with httpx.AsyncClient(timeout=60) as http:
        h = await _admin_headers(http, ep)
        r = await http.post(f"{ep.url}/admin/realms", headers=h, json={
            "realm": ep.realm, "enabled": True,
            "roles": {"realm": [{"name": n} for n in REALM_ROLES],
                      "client": {"raptor-gateway": [{"name": n} for n in GATEWAY_ROLES]}},
            "clients": [{"clientId": "raptor-gateway", "secret": "rehearsal-only", "serviceAccountsEnabled": True},
                        {"clientId": "probe", "publicClient": True, "directAccessGrantsEnabled": True}],
            "groups": [{"name": "staff"}]})
        r.raise_for_status()
        profile = (await http.get(f"{ep.url}/admin/realms/{ep.realm}/users/profile", headers=h)).json()
        profile["unmanagedAttributePolicy"] = "ADMIN_EDIT"
        (await http.put(f"{ep.url}/admin/realms/{ep.realm}/users/profile", headers=h, json=profile)).raise_for_status()


async def drop_realm(ep: KeycloakEndpoint) -> None:
    _check_realm(ep.realm)
    async with httpx.AsyncClient(timeout=60) as http:
        await http.delete(f"{ep.url}/admin/realms/{ep.realm}", headers=await _admin_headers(http, ep))


async def sign_in(ep: KeycloakEndpoint, username: str, password: str) -> str | None:
    """The `sub` of a password sign-in through the probe client, or None when it is refused."""
    async with httpx.AsyncClient(timeout=30) as http:
        r = await http.post(f"{ep.url}/realms/{ep.realm}/protocol/openid-connect/token",
                            data={"grant_type": "password", "client_id": "probe", "username": username,
                                  "password": password})
        if r.status_code != 200:
            return None
        payload = r.json()["access_token"].split(".")[1]
        return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["sub"]


# ── MemVID (Module 26) ────────────────────────────────────────────────────────
def _blob(name: str, size: int = 4096) -> bytes:
    """Stand-in .mv2 bytes: the tool copies them without parsing, so any content does."""
    out, seed = b"", name.encode()
    while len(out) < size:
        seed = hashlib.sha256(seed).digest()
        out += seed
    return out[:size]


def seed_memvid(root: Path, users: Users, now: float) -> dict[str, dict[str, float]]:
    """User directories as Module 26 writes them. alice: a live session over two shards, a session past
    the 365-day retention, a session its index lost, long-term and media stores (no retention).
    Returns the session index to put in Redis: user -> {session: last_active_at}."""
    day = 86400.0

    def put(user: str, rel: str, age_days: float) -> None:
        p = root / f"user_{users.src(user)}" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_blob(f"{user}/{rel}") if rel.endswith(".mv2") else json.dumps({"frames": {"1": {"frame_type": "session_turn"}}}).encode())
        os.utime(p, (now - age_days * day, now - age_days * day))
    for rel, age in (("session_s1_0.mv2", 3), ("session_s1_0.meta.json", 3), ("session_s1_1.mv2", 1),
                     ("session_s1_1.meta.json", 1), ("session_s2_0.mv2", 400), ("session_s2_0.meta.json", 400),
                     ("session_s3_0.mv2", 2), ("session_s3_0.meta.json", 2), ("long_term_0.mv2", 500),
                     ("long_term_0.meta.json", 500), ("media/image_ab12.mv2", 10), ("media/image_ab12.meta.json", 10)):
        put("alice", rel, age)
    for rel in ("session_s1_1.mv2.lock", "long_term_0.mv2.lock"):      # Module 26's flock files: empty
        p = root / f"user_{users.src('alice')}" / rel
        p.write_bytes(b"")
    for user in ("bob", "carol", "dave", "erin"):
        put(user, "session_t1_0.mv2", 5)
        put(user, "session_t1_0.meta.json", 5)
    return {"alice": {"s1": now - day, "s2": now - 400 * day}, "bob": {"t1": now - 5 * day},
            "carol": {"t1": now - 5 * day}, "dave": {"t1": now - 5 * day}, "erin": {"t1": now - 5 * day}}


async def seed_memvid_index(redis, users: Users, index: dict[str, dict[str, float]]) -> None:
    for name, sessions in index.items():
        uid = users.src(name)
        for sid, ts in sessions.items():
            await redis.zadd(f"memory:sessions:{uid}", {sid: ts})
            await redis.set(f"memory:session:{uid}:{sid}:created_at", str(ts - 3600))
            await redis.set(f"memory:session:{uid}:{sid}:turn_count", "4")


async def drop_memvid_index(redis, tag: str) -> None:
    if not re.fullmatch(r"[a-z0-9]{1,16}", tag):
        raise ValueError("a rehearsal tag is lowercase letters and digits")
    async for key in redis.scan_iter(match=f"memory:*rh{tag}-*"):
        await redis.delete(key)


# ── Module 04: lakeFS + S3 + asset_management ────────────────────────────────
# commit_history / audit_log as Module 04 creates them (asset_management/database.py)
ASSET_DDL = """
CREATE TABLE IF NOT EXISTS commit_history (
    asset_path VARCHAR(255), version_id VARCHAR(255), branch VARCHAR(255), updated_by VARCHAR(255),
    primary_filename VARCHAR(255), asset_key VARCHAR(255), associated_filenames JSONB,
    upload_date TIMESTAMPTZ, archive_date TIMESTAMPTZ, destroy_date TIMESTAMPTZ, status VARCHAR(50),
    checksum VARCHAR(255), correlation_id VARCHAR(255), cloned_from VARCHAR(255),
    PRIMARY KEY (asset_path, version_id, branch));
CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY, username VARCHAR(255), asset_path VARCHAR(255), version_id VARCHAR(255),
    branch VARCHAR(255), operation VARCHAR(50), timestamp TIMESTAMPTZ, success BOOLEAN, details TEXT);
"""


async def create_asset_databases(pg: PgEndpoint) -> None:
    _check_suffix(pg)
    admin = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password, database="postgres")
    try:
        db = pg.database("asset_management")
        if await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", db):
            raise ValueError(f"{db} already exists")
        await admin.execute(f'CREATE DATABASE "{db}"')
    finally:
        await admin.close()
    conn = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database=pg.database("asset_management"))
    try:
        await conn.execute(ASSET_DDL)
    finally:
        await conn.close()


async def drop_asset_databases(pg: PgEndpoint) -> None:
    _check_suffix(pg)
    admin = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password, database="postgres")
    try:
        await admin.execute(f'DROP DATABASE IF EXISTS "{pg.database("asset_management")}" WITH (FORCE)')
    finally:
        await admin.close()


class RehearsalLakeFS:
    """A throwaway repository rh<tag>-src on a rehearsal lakeFS, in its own bucket rh<tag>."""

    def __init__(self, url: str, access_key: str, secret_key: str, tag: str):
        if not re.fullmatch(r"[a-z0-9]{1,16}", tag):
            raise ValueError("a rehearsal tag is lowercase letters and digits")
        self.api, self.tag = f"{url.rstrip('/')}/api/v1", tag
        self.http = httpx.AsyncClient(auth=(access_key, secret_key), timeout=60)
        self.bucket, self.src_repo, self.dst_repo = f"rh{tag}", f"rh{tag}-src", f"rh{tag}-dst"

    async def create(self) -> None:
        r = await self.http.post(f"{self.api}/repositories", json={
            "name": self.src_repo, "storage_namespace": f"s3://{self.bucket}/src", "default_branch": "main"})
        r.raise_for_status()

    async def put(self, path: str, data: bytes) -> None:
        r = await self.http.post(f"{self.api}/repositories/{self.src_repo}/branches/main/objects",
                                 params={"path": path}, files={"content": (path.rsplit("/", 1)[-1], data)})
        r.raise_for_status()

    async def commit(self, message: str) -> str:
        r = await self.http.post(f"{self.api}/repositories/{self.src_repo}/branches/main/commits", json={"message": message})
        r.raise_for_status()
        return r.json()["id"]

    async def get(self, repo: str, ref: str, path: str) -> int:
        r = await self.http.get(f"{self.api}/repositories/{repo}/refs/{ref}/objects", params={"path": path})
        return r.status_code

    async def drop(self) -> None:
        for repo in (self.src_repo, self.dst_repo):
            await self.http.delete(f"{self.api}/repositories/{repo}")
        await self.http.aclose()


async def seed_assets(lf: RehearsalLakeFS, pg: PgEndpoint, users: Users, now: datetime) -> dict[str, str]:
    """Assets in Module 04's layout, one commit each, with their commit_history rows. Returns path -> version."""
    a, b, c, d, e = (users.src(n) for n in ("alice", "bob", "carol", "dave", "erin"))
    v: dict[str, str] = {}

    async def put(path: str, data: bytes) -> str:
        await lf.put(path, data)
        v[path] = await lf.commit(f"upload {path}")
        return v[path]
    rows = []

    def row(path: str, primary: str, branch: str, status: str, assoc=None, archive=None, destroy=None):
        rows.append((path, v[f"{path}/{primary}"], branch, branch, primary, json.dumps(assoc or []),
                     now - timedelta(days=30), archive, destroy, status))
    await put("videos/clip1/clip1.mp4", _blob("clip1", 70_000))
    await put("videos/clip1/face_t1.jpg", _blob("face_t1", 3000))
    row("videos/clip1", "clip1.mp4", a, "active", assoc=[["face_t1.jpg", v["videos/clip1/face_t1.jpg"]]])
    await put("documents/report/report.pdf", _blob("report"))
    row("documents/report", "report.pdf", a, "archived", archive=now - timedelta(days=1), destroy=now + timedelta(days=30))
    await put("documents/old/old.pdf", _blob("old"))
    row("documents/old", "old.pdf", a, "destroyed")
    await put("documents/expired/exp.pdf", _blob("expired"))
    row("documents/expired", "exp.pdf", a, "archived", destroy=now - timedelta(days=1))
    await put(f"identity/{a}/i1.jpg", _blob("photo-1"))
    await put(f"identity/{a}/i1.jpg", _blob("photo-2"))                    # a second version of the same photo
    await put("documents/b1/b1.txt", b"bob's file")
    row("documents/b1", "b1.txt", b, "active")
    await put("documents/c1/c1.txt", b"carol's file -- erased: GD-1 removed her rows")
    await put("documents/d1/d1.txt", b"dave's file")
    row("documents/d1", "d1.txt", d, "active")
    await put("documents/e1/e1.txt", b"erin's file")
    row("documents/e1", "e1.txt", e, "active")
    conn = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database=pg.database("asset_management"))
    try:
        await conn.executemany(
            "INSERT INTO commit_history (asset_path, version_id, branch, updated_by, primary_filename, "
            "associated_filenames, upload_date, archive_date, destroy_date, status) "
            "VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, $10)", rows)
        await conn.executemany(
            "INSERT INTO audit_log (username, asset_path, version_id, branch, operation, timestamp, success) "
            "VALUES ($1, $2, $3, $1, 'Upload', $4, true)",
            [(a, "videos/clip1", v["videos/clip1/clip1.mp4"], now), (c, "documents/c1", v["documents/c1/c1.txt"], now),
             (e, "documents/e1", v["documents/e1/e1.txt"], now)])
    finally:
        await conn.close()
    return v
