# Raptor Demo Frontend

React + Vite frontend for the Raptor video search system, styled after
OpenWebUI/ChatGPT/Claude.ai (sidebar nav + thread history, popover-based
progressive disclosure instead of permanently-visible advanced settings).

## Screens

| Screen | Description |
|---|---|
| Chat | RAG question answering over the knowledge base, with per-source citations (thumbnail, time range, score, expandable OCR/ASR/LVLM detail) and multi-thread history in the sidebar |
| File Upload | Upload video/audio/document files; triggers the backend AI processing pipeline |
| Video Search | Natural-language video search (BM25 + Vector + GraphRAG + TKG, cross-encoder reranked), with per-segment results (thumbnail, time range, score, jump-to-moment playback) |
| Upload History | Browse upload history; play, download, archive, delete; per-file identity grouping (bind/unbind detected faces) |
| Privacy | GDPR consent management: general-purpose (memory/analytics/benchmark) and biometric (voice_recording/face_detection/voice_clone) consent toggles, with a confirmation step before withdrawing a consent that has deletion side effects |

## Quick start

### Docker (recommended)

```bash
cp .env.example .env
# edit .env: set API_TARGET and DEMO_PORT
docker compose up -d --build
```

Open `http://<host>:<DEMO_PORT>` once the container is up.

### Local dev

```bash
npm install
cp .env.example .env
# set VITE_API_TARGET
npm run dev
```

## Environment variables

| Variable | Description | Default |
|---|---|---|
| `API_TARGET` | Raptor Gateway address (used by the Docker nginx proxy) | — |
| `DEMO_PORT` | Frontend's external port | `3000` |
| `TRANSCODE_GPU_ENABLE` | Whether the transcode sidecar attempts GPU encoding (falls back to CPU automatically when no GPU/NVENC is available) | `true` |
| `VITE_API_TARGET` | Vite dev server proxy target (local dev only; not needed for Docker) | same as `API_TARGET` |
| `VITE_FALLBACK_API_VERSION` | The API version is normally auto-detected from the gateway's `/health`; this is only a fallback for when `/health` is unreachable. Left empty, an unreachable `/health` fails loudly instead of silently guessing a version | empty |

## Architecture

```
nginx (port 80)
 ├── /            → React SPA (dist/)
 ├── /api/*       → proxy → Raptor Gateway (API_TARGET)
 └── /transcode/* → proxy → transcode sidecar (H.265 → H.264)
```

### Transcode sidecar

`transcode/` is a standalone Python FastAPI service that transcodes
browser-incompatible H.265 video to H.264 in real time. Started alongside
the frontend by `docker-compose.yml`; nginx proxies to it automatically.

## Key files

| File | Description |
|---|---|
| `src/components/VideoPlayer.jsx` | Shared video player: mp4/H.264, TS (mpegts.js), automatic H.265 transcode fallback, reports real aspect ratio via `onAspectRatio` |
| `src/components/Sidebar.jsx` | Persistent nav (screens + theme toggle + account) and chat thread history list |
| `src/components/ChatScreen.jsx` | Chat screen: multi-thread conversation, markdown rendering, per-source citation cards |
| `src/components/VideoIdentityDetail.jsx` | Shared identity-grouping panel (bind/unbind detected faces to a person), used by Upload History's file detail |
| `src/screens/VideoSearchScreen.jsx` | Video Search screen |
| `src/screens/HistoryScreen.jsx` | Upload History screen |
| `src/api/client.js` | All backend API calls, centralized |
| `DESIGN.md` / `PRODUCT.md` | Design system and product context (maintained via the `impeccable` skill) |

## Notes

- Login uses Keycloak; the token is managed by `AuthContext`.
- A presigned playback URL is re-fetched before every play rather than cached, so it can't go stale mid-session.
- Chat thread history persists in `localStorage` (`src/store/threads.js`), not on the backend.
