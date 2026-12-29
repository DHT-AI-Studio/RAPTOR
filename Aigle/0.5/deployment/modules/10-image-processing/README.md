# Image Processing Module

GPU-isolated image pipeline: VLM description + OCR in one pass, plus optional
moderation, driven by Kafka. Runs on the shared `raptor/media-worker` image (built by
[08-media-worker](../08-media-worker/)) — this module has no `build:` of its own;
`WORKER_TYPE` selects which service `main.py` dispatches to inside the container.

## Services

| Container | `WORKER_TYPE` | GPU | Role |
|---|---|---|---|
| `raptor-image-kafka-init` | — | — | One-shot: creates every topic below, then exits |
| `raptor-image-orchestrator` | `image_orchestrator` | no | Consumes `image-processing-requests`; fans out description + OCR requests, forwards to indexer; optional image moderation (below) |
| `raptor-image-processing` | `image_processing` | yes | InternVL3.5-4B VLM — handles **both** description and OCR requests; also exposes a synchronous HTTP API (below) |
| `raptor-image-indexer` | `image_indexer` | no | Consumes `image-indexer-requests`; publishes to the personal index (Module 25) |
| `raptor-image-cleanup` | — | — | `busybox` sidecar: deletes `/tmp/media_processing/image_processing/*` older than 24h, hourly |
| `raptor-image-gpu-watchdog` | — | — | Restarts `image-processing` if its `torch.cuda.is_available()` healthcheck goes unhealthy |

No container is named `aigle-*`, has a static IP, or resolves at `*.aigle.local` —
every service is reachable only by its docker-network alias (`raptor-image-*`), same
convention as the rest of this repo. (An earlier version of this README described a
"video-frame-description" service as part of this module — that belongs to
[11-video-processing](../11-video-processing/), not here.)

## Kafka topics

Created once by `image-kafka-init-topics`:

```
image-processing-requests ──▶ image-orchestrator ──┬─▶ image-description-requests ─┐
                                                     │         (image-processing)   ├─▶ image-processing-results
                                                     ├─▶ image-ocr-requests ─────────┘
                                                     └─▶ image-indexer-requests ──▶ image-indexer ──▶ image-indexer-results ──▶ personal-index-completed
```

`image-processing` consumes both `image-description-requests` and
`image-ocr-requests` — one GPU worker handling two request types, not two separate
workers. DLQs (`image-processing-dlq`, `image-indexer-dlq`) are written to, never
consumed — see the repo-wide known limitation in
[`docs/CHANGELOG.md`](../../../docs/CHANGELOG.md).

## Synchronous HTTP API

| Service | Port (`PORT_*`) | Purpose |
|---|---|---|
| `image-processing` | `PORT_IMAGE_SYNC_API` (8018) | Direct VLM call, bypassing Kafka |

## Image moderation (off by default)

`image-orchestrator` can screen images through Module 23's guard models before they
reach the pipeline: `IMAGE_MODERATION_ENABLED=false` (default), model
`IMAGE_MODERATION_MODEL` (default `shieldgemma-2`), fail-open
(`IMAGE_MODERATION_FAIL_MODE=open`) so a Module 23 outage never blocks processing.
See `worker/services/image_orchestrator_service/image_moderation.py`.

The image's two generated/extracted text fields -- the VLM-generated description
(becomes the image's Source.summary) and the OCR-extracted text (its own Chunk) -- are
also scanned, separately (the check above only ever looks at the raw image bytes):
`IMAGE_DESCRIPTION_SCAN_ENABLED=true` by default, `IMAGE_DESCRIPTION_SCAN_FAIL_MODE=open`,
one setting covering both. See `description_text_scan.py` in the same directory.

### Processing flow and guardrail timing

The orchestrator's own `state["step"]` field, Kafka-hop by Kafka-hop -- not just the
guardrail-relevant parts, so a state write at any step is traceable here. Every
moderation flag is reported exactly once, from `handle_index_completed`, which only
runs once Module 25's `personal-index-completed` event confirms the Source this flag
refers to actually exists; never earlier.

```mermaid
stateDiagram-v2
    [*] --> parallel_processing : handle_image_processing
    state parallel_processing {
        [*] --> Description
        Description --> [*]
        --
        [*] --> OCR
        OCR --> [*]
        --
        [*] --> ImageCheck : if IMAGE_MODERATION_ENABLED
        ImageCheck --> [*] : moderate_image() awaited inline<br/>(a plain HTTP call, not a Kafka round-trip)
    }
    parallel_processing --> merge : check_and_merge_results<br/>(whichever of description/OCR/image-check finishes last)
    note right of merge
        scan the VLM description AND the OCR text here
        (summary/text are the exact strings just merged)
        -> description_moderation_flag, ocr_moderation_flag + ocr_chunk_id
    end note
    merge --> save : indexer request sent
    save --> indexing : handle_save_result<br/>set_state (FULL REPLACE)<br/>--  explicitly carries moderation_flags + both text flags
    indexing --> complete : handle_index_completed<br/>(Module 25 personal-index-completed)
    note right of complete
        update_asset_status(active), THEN:
        image_moderation.report_flags() -- for the image itself
        report_moderation_flags() for the description (Source-level)
        report_moderation_flags() for the OCR text (its own Chunk, via ocr_chunk_id)
    end note
    parallel_processing --> error
    merge --> error
    save --> error
    indexing --> error
    complete --> [*]
    error --> [*]
```

| Flag source | Computed in | Reported in |
|---|---|---|
| Raw-image check | `run_moderation()`, parallel with description/OCR | `handle_index_completed` |
| Description-text scan (Source-level) | `check_and_merge_results` (state="merge") | `handle_index_completed` |
| OCR-text scan (its own Chunk, via `ocr_chunk_id`) | `check_and_merge_results` (state="merge") | `handle_index_completed` |

`handle_service_result`'s dispatch, and `run_moderation()`'s own `IMAGE_MODERATION_FAIL_MODE=closed`
path, both send a failure straight to `handle_processing_error` -- neither reaches
`handle_save_result`/`handle_index_completed`, so a failed job can never trigger a flag
report either.

## GPU

`image-processing` reserves one GPU (`IMAGE_PROCESSING_GPU`, default `0`) and caps
per-GPU memory at `MAX_MEMORY_PER_GPU` (default `36GiB`) for the VLM
(`VLM_MODEL_PATH`/`VLM_MODEL_REVISION`, pinned to a specific HF revision). A
`torch.cuda.is_available()` healthcheck backs the `image-gpu-watchdog` sidecar, same
pattern as module 16's training-watchdog.

## Key environment variables

Full reference: [`docs/VISION_PROCESSING_SETTINGS.md`](docs/VISION_PROCESSING_SETTINGS.md).

| Variable | Default | Used by |
|---|---|---|
| `VLM_MODEL_PATH` | `OpenGVLab/InternVL3_5-4B` | `image-processing` |
| `VLM_MODEL_REVISION` | pinned commit hash | `image-processing` |
| `MAX_MEMORY_PER_GPU` | `36GiB` | `image-processing` |
| `IMAGE_MODERATION_ENABLED` | `false` | `image-orchestrator` |
| `GUARDRAIL_URL` | `http://raptor-guardrail-service:8026` | `image-orchestrator` (moderation) |
| `ASSET_MANAGEMENT_URL` | `http://raptor-asset-management:8000` | `image-orchestrator` |

## Deploy

```bash
python build.py -m 10
```
