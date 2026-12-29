# Video Processing Module

GPU-isolated video pipeline: chunking/normalize, per-frame OCR + face detection +
VLM description, scene analysis, LLM summary/contextualization, personal-index
publishing, and graph ingestion — all Kafka-driven. Runs on the shared
`raptor/media-worker` image (built by [08-media-worker](../08-media-worker/)) — this
module has no `build:` of its own; `WORKER_TYPE` selects which service `main.py`
dispatches to inside the container.

## Services

| Container | `WORKER_TYPE` | GPU | Role |
|---|---|---|---|
| `raptor-video-kafka-init` | — | — | One-shot: creates every topic below, then exits |
| `raptor-video-orchestrator` | `video_orchestrator` | no | Consumes `video-processing-requests`; fans out to every stage below |
| `raptor-video-chunking` | `video_chunking` | optional | ffmpeg normalize/chunk (GPU hwaccel tier, falls back to CPU libx264 — see `VIDEO_NORMALIZE_TIMEOUT_SEC` and the NVENC known limitation in [`docs/CHANGELOG.md`](../../../docs/CHANGELOG.md)); also runs [video keyframe moderation](#video-keyframe-moderation) when `VIDEO_MODERATION_ENABLED=true` |
| `raptor-video-analysis` | `video_analysis` | no | Scene/shot analysis |
| `raptor-video-ocr-frame` | `video_ocr_frame` | yes | Per-frame OCR (PaddleOCR, `OCR_DET_MODEL`/`OCR_REC_MODEL`); also exposes a synchronous HTTP API |
| `raptor-video-face-detection` | `video_face_detection` | yes | Face detection, gated by consent (`FACE_DETECTION_ENABLED`, Module 33); also exposes a synchronous `/embed-face` API sharing the same resident ONNX session as its Kafka consumer |
| `raptor-video-frame-description` | `video_frame_description` | yes | InternVL3.5 VLM frame description; also exposes a synchronous HTTP API |
| `raptor-video-summary` | `video_summary` | no | LLM summary via Module 07 (Ollama, `INFERENCE_MODEL`) |
| `raptor-video-contextualize` | `video_contextualize` | no | LLM contextualization pass, also via Module 07 |
| `raptor-video-indexer` | `video_indexer` | no | Publishes to the personal index (Module 25) |
| `raptor-video-graph` | `video_graph` | no | Consumes `video-indexer-results` (triggered after indexing, not its own `-requests` topic); ingests into the graph layer |
| `raptor-video-cleanup` | — | — | `busybox` sidecar: deletes `/tmp/media_processing/video_processing/*` older than 24h, hourly |
| `raptor-video-gpu-watchdog` | — | — | Restarts chunking/ocr-frame/face-detection/frame-description if their `torch.cuda.is_available()` healthcheck goes unhealthy |

No container is named `aigle-*`, has a static IP, or resolves at `*.aigle.local` —
every service is reachable only by its docker-network alias (`raptor-video-*`), same
convention as the rest of this repo.

## Kafka topics

Created once by `video-kafka-init-topics`. Each stage has its own
`*-requests`/`*-results` set (most also have a `-dlq`, written to but never consumed
— see the repo-wide known limitation in
[`docs/CHANGELOG.md`](../../../docs/CHANGELOG.md)):

```
video-processing-requests ──▶ video-orchestrator ──┬─▶ video-chunking-requests        ──▶ video-chunking        ──▶ video-chunking-results
                                                     ├─▶ video-analysis-requests       ──▶ video-analysis        ──▶ video-analysis-results
                                                     ├─▶ video-ocr-frame-requests      ──▶ video-ocr-frame       ──▶ video-ocr-frame-results
                                                     ├─▶ video-face-detection-requests ──▶ video-face-detection  ──▶ video-face-detection-results
                                                     ├─▶ video-frame-description-requests ──▶ video-frame-description ──▶ video-frame-description-results
                                                     ├─▶ video-summary-requests        ──▶ video-summary         ──▶ video-summary-results
                                                     └─▶ video-contextualize-requests  ──▶ video-contextualize   ──▶ video-contextualize-results
                                                                                                                         │
                                                                               video-indexer-requests ──▶ video-indexer ──▶ video-indexer-results ──▶ video-graph
```

## Synchronous HTTP APIs

| Service | Port (`PORT_*`) | Purpose |
|---|---|---|
| `video-frame-description` | `PORT_VIDEO_FRAME_SYNC_API` (8031) | Direct VLM frame-description call, bypassing Kafka |
| `video-ocr-frame` | `PORT_VIDEO_OCR_SYNC` (8032) | Direct OCR call |
| `video-face-detection` | `PORT_VIDEO_FACE_SYNC` (8033) | `/embed-face`, same resident ONNX session its Kafka consumer uses |

Also calls out to `raptor-audio-recognizer:8019` (`AUDIO_SYNC_URL`, Module 09) for
audio transcription of a video's soundtrack.

## Face detection consent

`video-face-detection` only runs for users who granted `face_detection` consent,
checked against Module 33 (`PRIVACY_COMPLIANCE_URL`). `FACE_DETECTION_ENABLED=false`
stops the orchestrator from sending face-detection requests at all.

## Video keyframe moderation

Off unless `VIDEO_MODERATION_ENABLED=true`. `video-chunking` sends frames from each 10 s moment to Module 23's image
guard (ShieldGemma 2, `modality=video_frame`): one frame every `VIDEO_MODERATION_SAMPLE_EVERY_SEC` (default 2 s), the
first frame of any shorter shot between samples (at most 5 per moment), and the moment's 2 description keyframes.
Near-identical frames reuse the previous verdict.

Results are recorded, not enforced: a flagged video is still indexed and search doesn't filter on it.

- Per moment: `moderation_flags` on the moment's Module 25 chunk, plus a flag in `GET /moderation/flags` for review
- Per video: `unsafe` if any moment is, `error` if any moment couldn't be checked, else `safe`; stored in Module 04's
  asset metadata and on the video's Module 25 source

**GPU budget** (on Module 23's GPU; ShieldGemma 2 8-bit, ~0.4 s per frame on an RTX 4090, ~4.8 GB VRAM). Worst case,
with no repeated frames skipped:

| Video length | Every 2 s (default) | + shot cuts, at most | Every 1 s | + shot cuts, at most |
|---|---|---|---|---|
| 1 min | ~17 s | ~29 s | ~29 s | ~41 s |
| 10 min | ~3 min | ~5 min | ~5 min | ~7 min |
| 1 h | ~17 min | ~29 min | ~29 min | ~41 min |

Interviews, slides and other footage without short shots stay near the left column. Videos and image uploads share
Module 23's GPU queue.

| Variable | Default | Meaning |
|---|---|---|
| `VIDEO_MODERATION_ENABLED` | `false` | Turn moderation on |
| `VIDEO_MODERATION_SAMPLE_EVERY_SEC` | `2` | Sample interval |
| `VIDEO_MODERATION_SCENE_CUTS` | `true` | Also check shots shorter than the interval |
| `VIDEO_MODERATION_FAIL_MODE` | `open` | `open`: a frame without a verdict is counted and the video goes on; `closed`: the job fails |
| `GUARDRAIL_URL` | `http://raptor-guardrail-service:8026` | Module 23 |

Other tuning settings are listed in `docker-compose.yml` (`VIDEO_MODERATION_*`).

The moment's actual indexed text (OCR+ASR+LVLM description+contextual prefix -- what the
keyframe check above never looks at, only the images) is also scanned, separately,
by `video_indexer_service/moment_text_scan.py` (`VIDEO_MOMENT_TEXT_SCAN_ENABLED=true` by
default, `VIDEO_MOMENT_TEXT_SCAN_FAIL_MODE=open`). A guardrail block during the
contextualize step's own enrichment call (`video_contextualize_service/contextualize.py`)
is a second, independent source of the same kind of flag -- can't tell which moment in a
blocked batch triggered it, so every moment in that batch is flagged.

## Processing flow and guardrail timing

The orchestrator's own `state["step"]` field, Kafka-hop by Kafka-hop -- not just the
guardrail-relevant parts, so a state write at any step is traceable here. This is the
most complex of the four modules: 4 independent moderation-flag sources, all only ever
reported once Module 25's `personal-index-completed` event confirms the Chunk/Source
each flag refers to actually exists; never earlier. `handle_save_result`'s `set_state()`
is a full replace, so every flag key is carried through it explicitly -- two of the four
(the moment-text ones) are computed at different pipeline stages and so live in two
separate state keys until they're merged right before reporting.

```mermaid
stateDiagram-v2
    [*] --> chunking : handle_video_processing
    note right of chunking
        video_chunking_service
        keyframe image check
        -> moderation_flags (rollup) / chunking_moments
    end note
    chunking --> parallel_analysis : handle_chunking_result<br/>set_state -- moderation_flags, chunking_moments<br/>(also dispatches face detection, a side branch -- see below)
    state parallel_analysis {
        [*] --> VideoAnalysis
        VideoAnalysis --> [*]
        --
        [*] --> AudioAnalysis
        AudioAnalysis --> [*]
    }
    parallel_analysis --> summary : check_analysis_completion<br/>(video + audio both in -- face detection is NOT part of this join)
    note right of summary
        video_summary_service
        input + output guardrail check -- kept and flagged, not failed
        -> moderation_flag
    end note
    summary --> contextualize : handle_summary_result<br/>update_state (merge) -- moderation_flag
    note right of contextualize
        video_contextualize_service: per-moment enrichment call.
        A blocked batch flags every moment in it
        -> moderation_flagged_moment_texts_contextualize
    end note
    contextualize --> save : handle_contextualize_result<br/>update_state (merge) -- moderation_flagged_moment_texts_contextualize
    note right of save
        video_indexer_service
        moment text scan via moment_text_scan()
        -> moderation_flagged_moment_texts
    end note
    save --> indexing : handle_save_result<br/>set_state (FULL REPLACE)<br/>--  explicitly carries ALL FOUR flag fields forward
    indexing --> complete : handle_index_completed<br/>(Module 25 personal-index-completed)
    note right of complete
        update_asset_status(active), THEN:
        _report_moment_flags() -- keyframe check
        _report_summary_flag() -- whole-asset summary
        merge the two moment-text lists,
        then _report_moment_text_flags()
    end note
    chunking --> error
    parallel_analysis --> error
    summary --> error
    contextualize --> error
    save --> error
    indexing --> error
    complete --> [*]
    error --> [*]
```

Face detection is dispatched alongside `parallel_analysis` but is **not** part of this
state machine: `FACE_DETECTION_ENABLED`-gated, its result is recorded via
`_keep_face_result()` whenever it arrives (success, failure, or never), and never gates
any transition above -- a face-detection failure must never fail the video.

| Flag source | Computed in | State key | Reported in |
|---|---|---|---|
| Keyframe image check | `handle_chunking_result` | `moderation_flags` / `chunking_moments` | `handle_index_completed` → `_report_moment_flags` |
| Whole-asset summary flag (kept despite a block, not failed) | `handle_summary_result` | `moderation_flag` | `handle_index_completed` → `_report_summary_flag` |
| Blocked contextualize batch | `handle_contextualize_result` | `moderation_flagged_moment_texts_contextualize` | merged below |
| Moment-text scan | `handle_save_result` (reads indexer's response) | `moderation_flagged_moment_texts` | `handle_index_completed`, merged with the row above → `_report_moment_text_flags` |

`handle_service_result`'s dispatch sends `status in ("error", "failed")` straight to
`handle_processing_error` -- it never reaches `handle_save_result`/`handle_index_completed`,
so a failed job can never trigger a flag report either.

## GPU

Four services reserve a GPU: `video-chunking` (`VIDEO_CHUNKING_GPU`, ffmpeg hwaccel
only — see the NVENC multi-GPU known limitation in
[`docs/CHANGELOG.md`](../../../docs/CHANGELOG.md)), `video-ocr-frame`
(`VIDEO_OCR_GPU`), `video-face-detection` (`VIDEO_FACE_GPU`), and
`video-frame-description` (`VIDEO_FRAME_DESC_GPU`, default `2` — kept off the other
three's default `0` to spread VRAM load). Each has a `torch.cuda.is_available()`
healthcheck backing `video-gpu-watchdog`, same pattern as module 16's
training-watchdog.

## Key environment variables

Full reference: [`docs/VISION_PROCESSING_SETTINGS.md`](docs/VISION_PROCESSING_SETTINGS.md).

| Variable | Default | Used by |
|---|---|---|
| `VIDEO_NORMALIZE_TIMEOUT_SEC` | `600` | `video-chunking` |
| `VLM_MODEL_PATH` | `OpenGVLab/InternVL3_5-1B` | `video-frame-description` |
| `OCR_DET_MODEL` / `OCR_REC_MODEL` | `PP-OCRv5_mobile_det` / `_rec` | `video-ocr-frame` |
| `FACE_DETECTION_ENABLED` | `true` | `video-orchestrator` (gates sending face-detection requests) |
| `FACE_DET_THRESHOLD` | `0.5` | `video-face-detection` |
| `VIDEO_MODERATION_ENABLED` | `false` | `video-chunking` (keyframe moderation; see [Video keyframe moderation](#video-keyframe-moderation)) |
| `INFERENCE_MODEL` | `gemma4:12b` | `video-summary`, `video-contextualize` (Module 07) |

## Deploy

```bash
python build.py -m 11
```
