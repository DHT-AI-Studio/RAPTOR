# RAPTOR v1.0 Roadmap

> Status: **draft for team review** · Prepared 2026-12-17 · Baseline: Aigle 0.5 (`main` @ `fd725b5`)
>
> Sources: root `README.md` (§ Future Development Roadmap, Release Timeline), `Aigle/0.5/README.md`,
> `Aigle/0.5/docs/CHANGELOG.md` (Known Limitations), `.github/workflows/ci.yml`, module tree under
> `Aigle/0.5/deployment/modules/`, and the project's LLM model policy.

---

## 1. Where we are

### 1.1 What the README promises for v1.0

The README's v1.0 commitment is three lines:

| Item | README text |
| ---- | ----------- |
| #14 Kubernetes Production Deployment | Helm charts, horizontal/vertical autoscaling, service mesh, dev/staging/prod environments |
| #15 Centralized Logging & Observability | ELK stack, log shipping from 30+ services, retention, log analytics, distributed tracing |
| Release Timeline | "**v1.0 — Q4 2026 — Production ready — Kubernetes, ELK Stack, 99.9% SLA**" |

Items #1–#13 (video understanding, moderation/compliance, GraphRAG, A2A, temporal KG, BM25,
contextual embeddings, MCP, memory, personal DB, real-time audio, guardrail, gRPC) are marked
delivered across 0.3 → 0.5.

### 1.2 The gap between "delivered" and "production ready"

Reading the README against the 0.5 CHANGELOG and the code, v1.0 is much more than K8s + ELK.
The feature surface is largely built; what is missing is **hardening, operability and a stable
contract**:

| Area | Current state (0.5) | Why it blocks "production ready" |
| ---- | ------------------- | -------------------------------- |
| **CI** | `ci.yml` runs only a secret scan and an offline docs link check. ~380 `test_*.py` files exist under `Aigle/0.5` but none run in CI. | No automated regression gate; the guardrail incident below went unnoticed for a full release. |
| **Guardrail enforcement** | PR #34 fixed 4 of 6 entry points that *reported* themselves integrated but screened nothing (defaults off, timeouts failing open, wrong payload shape, pre-auth ordering). Module 18's MCP tool-call check has never existed. No policy has ever been activated — only the policy-free guard-model check runs. | Safety controls must be verified by tests, not self-reported status. |
| **Pipeline reliability** | ~21 media DLQ topics (modules 09–12) have no consumer, alerting, or retry; failed jobs vanish silently. NVENC multi-GPU driver bug has a pinning workaround only. | Silent data loss is incompatible with an SLA. |
| **High availability** | Redis runs standalone by default; one shared PostgreSQL (`raptor-postgres`); Keycloak on its own embedded PostgreSQL; ArcadeDB as a single server (verify). | 99.9% (≈ 43 min/month downtime) is not reachable with single-instance stateful dependencies. |
| **API contract** | Routes are versioned by release (`/api/0.5/...`); gRPC has 4 permanently `UNIMPLEMENTED` RPCs plus partial `StreamVideoSegment`, `JobSession`, `AnalyzeStream`. | A 1.0 contract must not change path on every release, and must not ship stubs. |
| **Identity** | MCP stdio transport collapses every caller into one shared service identity. Tenancy is strictly one Keycloak user = one `branch_id`; no shared workspaces. | Per-user audit and least privilege break on the stdio path; enterprise buyers will ask for team workspaces. |
| **Observability** | Module 14 already ships Prometheus, Grafana, Alertmanager, Loki/Promtail, DCGM, cAdvisor and exporters, but still scrapes retired module 17 (OpenSearch / hybrid-search). No distributed tracing. | README says "ELK" while the stack is already Loki-based; the decision needs to be made explicitly (see §5). |
| **Architecture portability** | Module 16 (training) is amd64-only; modules 17/19/20 unverified on arm64. | v1.0 claims dual-arch. |
| **Model policy** | Qwen defaults remain in modules 07, 15, 16, 21, 22, 23 and the root `.env.example`; InternVL in 07, 10, 11, 12, 27, 29, 36. These are grandfathered **only until v1.0**. | v1.0 is the hard deadline to replace them with Gemma / Llama / Mistral-family models. |
| **Repository hygiene** | Deprecated modules 17/19/20 still in tree and still referenced (module 18 deps, module 15 `HYBRID_SEARCH_URL`, monitoring scrapes); placeholder modules 28/30/31/32 contain only a README; module 03 still starts an unused Qdrant. | Confusing for operators; dead wiring hides real dependencies. |

### 1.3 README inconsistencies to fix (doc debt)

- Python badge says **3.8+**; prerequisites say **3.10+**.
- "Built With" still lists Qdrant, LangChain-only orchestration and ELK; Qdrant/OpenSearch/Neo4j were replaced by ArcadeDB (module 24/25) in 0.4.
- "Enterprise Ready → Scalable Architecture: **Kubernetes-native deployment**" is listed as a current capability; it is a v1.0 goal.
- Module count: root README says "36 module IDs, 28 independently deployable"; `Aigle/0.5/README.md` says "32 modules".
- Grafana port differs between docs (`3031` vs `3000`).
- Features section says MCP screening **and the gRPC interceptor** are still in progress; after PR #34 only module 18's MCP check remains open — update to match the CHANGELOG.
- "Additional Resources → API Reference (Coming soon)" although `API_REFERENCE.md` exists.
- License block reads "Copyright 2025".
- Release Timeline: v1.0 "Q4 2026" — see the re-baseline in §3.

---

## 2. Definition of v1.0 (exit criteria)

v1.0 ships when **all** of the following are true. Each line is testable.

1. **Deploy**: the full live module set installs on Kubernetes from a single Helm umbrella chart (dev / staging / prod values), on both amd64 and arm64, with GPU scheduling. Docker Compose remains supported for single-host evaluation.
2. **Availability**: the request path (Gateway 13, Personal DB 25, Chat 15, Agent Protocol 21, MCP 27, gRPC 36, Keycloak 06) survives the loss of any one node; stateful dependencies run replicated. 99.9% monthly availability of the API Gateway is demonstrated over a 30-day staging soak before GA.
3. **Observability**: every service emits structured logs, Prometheus metrics, and OpenTelemetry traces correlated by request ID; SLO dashboards and paging alerts exist for the gateway, ingest pipeline, and DLQ depth.
4. **No silent failure**: every Kafka DLQ has a consumer, a retry policy, and an alert; a failed upload is visible to the user via job status.
5. **Security**: guardrail input/output screening is enforced at all registered entry points and proven by CI tests (not by `/guardrail/coverage` self-report); at least one default policy is shipped and active; no shared identity on any transport; images are scanned and signed; an external penetration test has no open high/critical findings.
6. **Stable API**: REST under `/api/v1/` and gRPC `raptor.v1` with no `UNIMPLEMENTED` RPCs in the published contract; a written deprecation policy (minimum one minor release of overlap).
7. **Quality gate**: CI runs unit tests for every live module, contract tests against the OpenAPI/protobuf specs, image builds for both architectures, and a nightly end-to-end smoke test (`api_smoke_test.py`) on a real GPU deployment.
8. **Model policy**: no Qwen or InternVL default anywhere in the shipped configuration.
9. **Clean tree**: deprecated modules 17/19/20 and empty placeholders removed from the release; no runtime or monitoring reference to them.
10. **Docs**: operator guide (install, upgrade, backup/restore, DR), SLA/SLO statement, upgrade guide from 0.5, and a README consistent with the code.

---

## 3. Release plan

The README's "v1.0 — Q4 2026" date has effectively arrived with the platform not yet meeting the
criteria above. Proposed re-baseline (dates are proposals for the team to confirm):

| Release | Target | Theme | Exit gate |
| ------- | ------ | ----- | --------- |
| **0.6** "Harden" | end of Feb 2027 | Close every 0.5 known limitation; CI quality gate; repo cleanup | CHANGELOG known-limitations list for 0.5 is empty or explicitly deferred to post-1.0 |
| **0.7** "Operate" | end of Apr 2027 | Kubernetes/Helm, HA stateful services, OpenTelemetry tracing, `/api/v1` contract | Full platform installs from Helm on a staging cluster; first chaos test passes |
| **0.9 RC** | end of May 2027 | Model-policy migration complete, pen test, 30-day SLO soak starts | Feature freeze; only fixes merge |
| **1.0 GA** | end of Jun 2027 | Production ready | All §2 criteria met |

Critical path: **CI gate (0.6) → Helm + HA (0.7) → 30-day soak (RC) → GA.** The soak alone fixes
GA at least one month after RC.

---

## 4. Workstreams

Each workstream lists the target release for each item. "M" = module number.

### W1 — Quality gate & CI *(0.6, start first)*

- Add CI jobs: `pytest` per live module (matrix), `ruff`/type check, Docker build for amd64 + arm64 (`buildx`), Trivy image scan.
- Contract tests: OpenAPI snapshot for M13; `buf breaking` for M36 protobufs.
- Guardrail regression suite: for every entry point listed by `GET /guardrail/coverage/integration`, an unsafe prompt must be blocked and a safe one must pass — turns the PR #34 live checks into permanent tests.
- Nightly GPU smoke test on a self-hosted runner (upload → process → search → chat) using `api_smoke_test.py`.
- Replace the README's removed "Testing Status" table with a CI-generated module status badge set.

### W2 — Reliability of the media pipeline *(0.6)*

- DLQ consumer service for the ~21 `*-dlq` topics of M09–M12: bounded retries with backoff, poison-message parking, Prometheus metrics, Alertmanager rules (reuse M25's `personal-index-requests-dlq` pattern).
- Surface processing failures in job status (`GetJob` / `WatchJob`, REST job endpoint).
- NVENC: automatic per-GPU encoder probe at worker start, with CPU (`libx264`) fallback, replacing the manual `VIDEO_CHUNKING_GPU` pin.
- Idempotent re-processing of an asset (reprocess endpoint) for recovery.

### W3 — Security, identity & guardrails *(0.6 → RC)*

- Implement M18 query-orchestrator MCP tool-call screening (the one remaining unscreened entry point). *(0.6)*
- MCP stdio transport: require a per-user token (OAuth device flow or a token supplied by env/config) — remove the shared-identity fallback. *(0.6)*
- Ship and activate a default guardrail policy set; enable guardrail by default in production values; keep fail-closed behaviour configurable per route. *(0.7)*
- Secrets: move from `.env` files to Kubernetes Secrets with an External Secrets / Vault option. *(0.7)*
- TLS everywhere on the request path; mTLS inside the mesh. *(0.7)*
- Supply chain: SBOM + cosign-signed images, pinned base images. *(0.7)*
- External penetration test and remediation. *(RC)*

### W4 — Kubernetes & high availability *(0.7)* — README item #14

- Helm umbrella chart with one sub-chart per live module; values for dev / staging / prod; GPU node pools via NVIDIA GPU Operator and node selectors per M07–M12, M16, M18, M23, M25, M26, M35.
- Stateful services via operators where mature: PostgreSQL (e.g. CloudNativePG), Redis (sentinel or cluster), Kafka (Strimzi, KRaft), Keycloak with external HA database; SeaweedFS + LakeFS replicated.
- ArcadeDB (M24) HA: evaluate ArcadeDB's replication mode; define RPO/RTO and backup/restore for per-user databases — **highest technical risk**, see §6.
- Replace NFS (M01) shared storage with a CSI-backed storage class / object storage where possible.
- HPA on CPU services, KEDA on Kafka lag for media workers; PodDisruptionBudgets; readiness/liveness probes for every service.
- Service mesh (Istio or Linkerd) for mTLS, retries and traffic shifting — decide in 0.7 whether the mesh is required at GA or optional.
- Translate `build.py` dependency order into Helm hooks / init containers; keep `build.py` for Compose.

### W5 — Observability *(0.7)* — README item #15

- **Decision needed (§5):** keep the existing Loki-based stack vs. adopt ELK as the README states.
- OpenTelemetry SDK in every FastAPI service and the gRPC gateway; trace context propagated through Kafka headers so one upload can be followed end to end.
- Structured JSON logging with request/user/job IDs everywhere.
- SLO dashboards (availability, p95 latency, ingest throughput, DLQ depth, GPU utilisation) and multi-window burn-rate alerts.
- Remove the M17 / OpenSearch scrape jobs; add scrape targets for M22–M36 that are missing.
- Log retention and PII redaction aligned with M33 privacy policies.

### W6 — API stability *(0.7)*

- Introduce `/api/v1/` as the stable REST prefix; keep `/api/0.5/` as an alias for one minor release with deprecation headers.
- gRPC: publish `raptor.v1`; either implement or remove from the contract `GetAsset`, `Chat`, `GetJobStatus`, `StreamVideo`; implement `StreamVideoSegment` `video_id` source, `JobSession` cancel/control, and `AnalyzeStream` result events (or drop them from v1).
- Publish a versioned Python SDK (`raptor_client.py` → PyPI package) generated from the specs.
- Written API lifecycle and deprecation policy.

### W7 — Model-policy migration *(0.7 → RC, hard deadline GA)*

- Replace Qwen defaults in M07, M15, M16, M21, M22, M23 and the root `.env.example` with Gemma / Llama / Mistral-family models.
- Replace InternVL (M07, M10, M11, M12, M27, M29, M36) with a compliant VLM (e.g. Gemma 3 vision, Llama 3.2 Vision, Pixtral) — benchmark first with M22 on our own media set; video frame description quality is the main risk.
- Re-run the benchmark suite on the new defaults and publish results in the release notes.
- Re-validate VRAM sizing (README currently states 24 GB+ / 36 GB+ for InternVL).

### W8 — Platform completeness *(0.6 → 0.7)*

- M16 training service: move to a multi-arch PyTorch base image so it runs on GB10/GX10.
- Verify or remove M17/M19/M20 (see W9).
- Real-time audio (M34) and inference (M35): resolve the open "preview status" question from the CHANGELOG and state their support level for 1.0.
- Upgrade path: a migration tool and documented procedure from 0.5 data (ArcadeDB per-user DBs, MemVID, Postgres schemas) to 1.0.

### W9 — Repository cleanup *(0.6)*

- Remove deprecated M17/M19/M20 from the release tree (keep in the 0.5 tag for rollback); delete the commented-out call paths in M04, M09–M12, M15, M21; drop `HYBRID_SEARCH_URL` and M18's stale dependency on them.
- Remove M03's unused Qdrant container.
- Move placeholder modules M28, M30, M31, M32 out of the release (separate repo or `examples/`), since they ship no code.
- Fix every README inconsistency listed in §1.3.

### W10 — Docs & community *(RC)*

- Operator guide: install on K8s, sizing, upgrade, backup/restore, disaster recovery, runbooks for each alert.
- SLA/SLO statement and support policy (supported versions, security fix window) in `SECURITY.md`.
- Deliver the README's "coming soon" items that matter for adoption: examples repository and tutorials. Wiki/Discord/video are optional for GA.

---

## 5. Decisions needed from the team

| # | Decision | Options | Recommendation |
| - | -------- | ------- | -------------- |
| D1 | v1.0 date | Keep Q4 2026 (ship as-is) / re-baseline | Re-baseline to **June 2027** (§3); keeping Q4 2026 would mean shipping without HA, tracing or CI. |
| D2 | Logging stack | ELK (README) / Loki + Grafana + Tempo (already partly in M14) | **Loki + Tempo + OpenTelemetry**: already deployed, lighter, one UI (Grafana); update README item #15 accordingly. |
| D3 | Meaning of "99.9% SLA" | Contractual SLA / internal SLO target | Treat as an **SLO for the reference deployment**; a contractual SLA belongs to the enterprise offering. |
| D4 | Service mesh at GA | Required / optional | Optional at GA; mTLS can come from the mesh *or* app-level TLS. |
| D5 | Multi-user workspaces | In 1.0 / post-1.0 | **Post-1.0** (1.1): the one-user-one-branch model is documented as intentional, and changing it touches every module. |
| D6 | Replacement VLM for InternVL | Gemma 3 vision / Llama 3.2 Vision / Pixtral | Decide after a W7 benchmark on our media set, by end of 0.7. |
| D7 | Deprecated & placeholder modules | Keep in tree / remove | Remove from the 1.0 tree; preserve in the 0.5 tag. |

---

## 6. Risks

| Risk | Impact | Mitigation |
| ---- | ------ | ---------- |
| ArcadeDB HA / backup at per-user-database scale is unproven | Blocks the availability criterion | Spike in early 0.7; define RPO/RTO; fallback is warm standby + scheduled per-user exports |
| Replacing InternVL lowers video/image description quality | Search and RAG quality regression | Benchmark with M22 before switching; keep the model configurable |
| GPU scheduling on K8s across amd64 + arm64 (GB10) | Helm install fails on half the fleet | Multi-arch CI builds from 0.6; arm64 staging nodes |
| NVIDIA NVENC driver bug recurs | Video pipeline stalls | Automatic probe + CPU fallback (W2) |
| Small team, wide surface (28 deployable modules) | Schedule slip | Cut scope by removing deprecated/placeholder modules (W9) and declaring support tiers (core vs. experimental) for 1.0 |
| Only 2 CI jobs today | Regressions land unnoticed during the hardening push | W1 starts first and gates all later work |

---

## 7. Out of scope for v1.0 (post-1.0 candidates)

- Multi-user / team workspaces and shared tenants (D5).
- Self-learning / self-tuning agent behaviour beyond what 0.3 delivered.
- Managed cloud (SaaS) offering and contractual SLA.
- New placeholder modules (carbon review, museum CMS, ComfyUI, 3D rig) as supported products.

---

## 8. Proposed README update (after the team agrees)

Replace the README's items #14–#15 and the Release Timeline row for v1.0 with:

| Version | Target | Focus | Key Features |
| ------- | ------ | ----- | ------------ |
| **v0.6** | Feb 2027 | Hardening | CI quality gate, DLQ handling, guardrail coverage 6/6, per-user MCP identity, repo cleanup |
| **v0.7** | Apr 2027 | Operability | Helm/Kubernetes, HA stateful services, OpenTelemetry tracing, stable `/api/v1` + gRPC `raptor.v1` |
| **v1.0** | Jun 2027 | Production ready | 99.9% SLO on the reference deployment, policy-compliant default models, operator guide, pen-tested |
