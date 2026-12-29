# RAPTOR — Open-Source Multimodal AI Framework & Agent Harness

<p align="center">
  <img src="RAPTOR_LOGO.png" alt="RAPTOR Logo" width="200"/>
</p>

<p align="center">
  <strong>Open-Source Multimodal AI Framework &amp; Agent Harness</strong><br>
  An enterprise AI runtime for building agentic applications over video, audio, images, documents, and organizational knowledge
</p>

<p align="center">
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License">
  </a>
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/releases">
    <img src="https://img.shields.io/badge/version-Aigle%200.5.1%20(Community%20Beta)-orange.svg" alt="Version">
  </a>
  <img src="https://img.shields.io/badge/status-Beta-yellow.svg" alt="Status">
  <img src="https://img.shields.io/badge/python-3.8%2B-blue.svg" alt="Python">
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/stargazers">
    <img src="https://img.shields.io/github/stars/DHT-AI-Studio/RAPTOR?style=social" alt="GitHub stars">
  </a>
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/network/members">
    <img src="https://img.shields.io/github/forks/DHT-AI-Studio/RAPTOR?style=social" alt="GitHub forks">
  </a>
</p>

<p align="center">
  <a href="#-about-raptor">About</a> •
  <a href="#-features">Features</a> •
  <a href="#-installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#-documentation">Documentation</a> •
  <a href="#-contributing">Contributing</a> •
  <a href="https://dhtsolution.com/">Website</a>
</p>

---

**RAPTOR** is an enterprise AI runtime for building agentic applications over video, audio, images, documents, and organizational knowledge — providing MCP tools, A2A orchestration, persistent memory, hybrid RAG, GraphRAG, evaluation, guardrails, and model lifecycle services. Developed by the **DHT Taiwan Team** at [DHT Solutions](https://dhtsolution.com/).

## 🚀 Current Release

**Aigle 0.5.1** - Community Beta (December 2026)

Aigle 0.5.1 is a maintenance release of Aigle 0.5, in the same `Aigle/0.5/` folder. It adds backup, restore and rollback tools, guardrail screening at all six registered entry points, faster speech recognition on both amd64 and ARM64, fixes for long videos in audio analysis, OpenTelemetry tracing, and the remaining gRPC RPCs (`GetAsset`, `Chat`). Read the upgrade notes in [`Aigle/0.5/docs/CHANGELOG.md`](Aigle/0.5/docs/CHANGELOG.md) before upgrading: several settings are now required and startup fails without them.

This release continues the open-source RAPTOR framework, codenamed "Aigle". Release 0.5 grows the platform to **36 module IDs, 28 of them independently deployable** (three earlier modules — hybrid-search, graph-database, graph-service — stay retired and kept only for rollback; four more are empty placeholders reserved for future modules) driven by the same single build system (`Aigle/0.5/deployment/modules/build.py`), and delivers the v0.5 roadmap: a dedicated gRPC gateway, real-time audio chat, a cross-service GDPR/CCPA privacy-compliance service, and a split-out LLM inference service for text and voice.

**Highlights:**

- 🔊 **Real-time Audio** — WebSocket/gRPC voice chat with streaming VAD, speech-to-text, and text-to-speech, ticket-based auth, barge-in, and session resume (module 34)
- 🌐 **gRPC Gateway** — a strictly versioned protobuf API alongside the existing REST gateway, covering search, asset transfer, and job tracking with streaming support (module 36)
- 🔒 **Privacy Compliance Service** — cross-service GDPR/CCPA erasure, export, DSAR, consent, retention, and legal-hold workflows (module 33)
- 🤖 **LLM Inference Service** — text (translate/summarize/complete/transform) and voice (diarize/STT/TTS/clone) APIs split out on top of Module 07 (module 35)
- 📄 **Document Processing Agent** — now independently deployable (classify/extract/summarize/compare/qa/parse_table/search) (module 29)
- 💻 **ARM64/GB10 support** — every currently-deployable module except the training service now builds and runs on both amd64 and arm64, confirmed on real GB10/GX10 hardware
- 🔌 **MCP Server, Memory Service, Personal DB, Guardrail, Benchmark** — carried over from Aigle 0.4 (see [Features](#-features) below)

Known limitations for this release (the training service's amd64-only build, no consumer for the media-pipeline dead-letter queues, the fixed account used by MCP over stdio, and others) are tracked in [`Aigle/0.5/docs/CHANGELOG.md`](Aigle/0.5/docs/CHANGELOG.md).

See [`Aigle/0.5/README.md`](Aigle/0.5/README.md) for the module reference, [`Aigle/0.5/docs/BUILD.md`](Aigle/0.5/docs/BUILD.md) for the build guide, [`Aigle/0.5/docs/API_REFERENCE.md`](Aigle/0.5/docs/API_REFERENCE.md) for the API reference, and [`Aigle/0.5/docs/MCP_REFERENCE.md`](Aigle/0.5/docs/MCP_REFERENCE.md) for the MCP reference.

### 🧪 Evaluation and Testing API (Aigle 0.5)

To help developers get started with the RAPTOR framework quickly and easily, we've deployed a **test run API** on DHT's development infrastructure. This evaluation API allows developers to:

- **Test and evaluate** RAPTOR capabilities without setting up infrastructure
- **Develop AI applications** using the RAPTOR framework with zero deployment overhead
- **Utilize DHT resources** for testing and development purposes
- **Prototype faster** by accessing pre-configured AI services

This is an excellent way to explore RAPTOR's features, build proof-of-concepts, and validate your use cases before deploying your own infrastructure.

**🔗 Access the Evaluation API:**  
[http://raptor_open_0_5_api.dhtsolution.com:8012/](http://raptor_open_0_5_api.dhtsolution.com:8012/)

For detailed API documentation, usage examples, and access instructions, see [`Aigle/0.5/docs/API_REFERENCE.md`](Aigle/0.5/docs/API_REFERENCE.md) or visit the link above.

> **Note:** This is a development environment intended for evaluation and testing purposes. For production deployments, please refer to the [Installation](#-installation) and [Development](#development) sections below.

## 📋 Table of Contents

- [About RAPTOR](#about-raptor)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Documentation](#documentation)
- [Community & Support](#community--support)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## 🎯 About RAPTOR

**RAPTOR** is an open-source **multimodal AI framework and agent harness** — an enterprise AI runtime for building agentic applications over video, audio, images, documents, and organizational knowledge. Rather than a single content-search product, RAPTOR is a platform of composable services that an agent (or a human developer) can call directly: MCP tools and A2A orchestration for agent interoperability, persistent multimodal memory, hybrid BM25/vector RAG, GraphRAG and temporal knowledge graphs, pipeline evaluation and benchmarking, LLM guardrails, and model lifecycle management — all exposed as REST, MCP, and A2A interfaces over the same per-user isolated index.

### Business Value Proposition

- **85% reduction** in manual content tagging and metadata generation
- **10x faster** content discovery through semantic search
- **60% improvement** in content reuse and operational efficiency
- **Real-time insights** from video, audio, and document content
- **Agent-ready by default** — every capability above is callable by an LLM agent (MCP), another agent framework (A2A), or a human developer (REST), not locked behind a single interface

### Strategic Differentiators

1. **Agent-Native Interfaces**: MCP tools and A2A orchestration (agent cards, JSON-RPC, five spec-compliant sub-agents) expose the platform to LLM agents and other agent frameworks, not just human API callers
2. **AI-Native Architecture**: Built from the ground up around LLM orchestration and vector search
3. **Multi-Modal Understanding**: Unified analysis across video, audio, image, and text
4. **Semantic Intelligence**: Hybrid BM25 + vector search plus GraphRAG and temporal knowledge graphs for context-aware retrieval, not just keyword matching
5. **Composable Enterprise Services**: Persistent memory, LLM guardrails, pipeline benchmarking, and model lifecycle management as first-class, independently deployable services
6. **Open + Enterprise Model**: Open-source core with premium enterprise features; Docker Compose today, with a Kubernetes-native production path planned for v1.0

## ✨ Features

### Version Aigle 0.5.1

- **Backup, restore and rollback**: checksummed backups, a backup → restore → verify drill that reports RPO and RTO, and tools to move data from 0.4 to 0.5 and back
- **Guardrail coverage**: all six registered entry points are screened, including the gRPC interceptor, and strict mode fails closed when screening is unavailable; MCP tools are screened through the chat, A2A and search routes, but its memory-write, memory-retrieve and temporal tools are not
- **Media pipeline**: faster speech recognition on amd64 and ARM64, long videos no longer fail in audio analysis, single-pass keyframe extraction
- **Observability**: OpenTelemetry traces in Tempo across chat, A2A, MCP and media processing; a richer gateway access log; `/health` reports the build
- **gRPC Gateway**: `GetAsset` and `Chat` are implemented; `GetJobStatus` and `StreamVideo` are removed in favor of `GetJob`/`WatchJob` and `StreamVideoSegment`
- **Security**: no default secrets in code, a CI scan for weak defaults, OpenSearch certificate checks on by default

### Version Aigle 0.5

New in this release:

- **Real-time Audio**: WebSocket and gRPC voice chat — streaming VAD, speech-to-text, text-to-speech, ticket-based auth, barge-in, and disconnect/resume (module 34)
- **gRPC Gateway**: a strictly versioned protobuf API for search, asset transfer, and job tracking alongside the existing REST gateway, with streaming support; a few RPCs are permanently unimplemented this release — see [`Aigle/0.5/docs/CHANGELOG.md`](Aigle/0.5/docs/CHANGELOG.md) (module 36)
- **Privacy Compliance Service**: cross-service GDPR/CCPA erasure, export, DSAR, consent management, retention policy, and legal-hold workflows (module 33)
- **LLM Inference Service**: text (translate/summarize/complete/transform) and voice (diarize/STT/TTS/clone) task APIs, split out on top of Module 07's model registry and runtime (module 35)
- **Document Processing Agent**: now independently deployable — classify/extract/summarize/compare/qa/parse_table/search over documents (module 29)
- **ARM64/GB10 support**: every currently-deployable module except the training service builds and runs on both amd64 and arm64, confirmed on real GB10/GX10 hardware
- **Guardrail coverage, mostly extended**: Module 23's moderation auto-flagging and the A2A host orchestrator's guardrail pre-check both shipped this release; MCP tool-call input screening and the gRPC unary interceptor were still in progress in 0.5.0; 0.5.1 completes the gRPC interceptor and screens MCP tools on the chat, A2A and search routes — full status in [`Aigle/0.5/docs/CHANGELOG.md`](Aigle/0.5/docs/CHANGELOG.md)

Carried over from Aigle 0.4:

- **MCP Interfaces**: Model Context Protocol tools/resources over search, RAG, asset, and memory APIs, plus MCP Prompts (module 27)
- **Memory Service**: persistent per-user/per-session facts, preferences, conversation history, and multimedia memory on MemVID, with hybrid semantic + BM25 retrieval, layered under the existing Redis short-term chat cache (module 26)
- **Personal DB Service**: one physically isolated ArcadeDB database per user — unified vector, BM25, and graph storage replacing the old per-user Qdrant + OpenSearch + Neo4j trio (modules 24/25)
- **Benchmark Service**: schema-driven scoring (keyword match, exact/regex match, cosine similarity, LLM-as-judge) with run history and pairwise comparison (module 22)

Carried over from Aigle 0.3:

- **Modular Deployment System**: one build entry point (`build.py`) — start, stop, rebuild, or inspect any subset of the platform
- **Hybrid Search & GraphRAG**: now served per-user through Module 25's ArcadeDB index (BM25 + vector + graph + temporal facts), replacing the original OpenSearch/Qdrant/Neo4j-backed implementation
- **A2A Agent Orchestration**: JSON-RPC agent-to-agent discovery and multi-agent RAG pipelines
- **Video-centric Search API**: results aggregated per video with the most relevant time segments
- **Branch-based Multi-tenancy**: full `branch_id` isolation across upload, processing, indexing, and retrieval
- **Demo Web Frontend**: React + Vite UI for upload, video search, and history management

Carried over from Aigle 0.2:

#### Core Capabilities

- **Multi-Modal Content Analysis**: Process and understand video, audio, images, and text
- **Semantic Search Engine**: Context-aware search using vector embeddings
- **AI-Powered Metadata Generation**: Automated tagging and content classification
- **LLM Orchestration**: Flexible integration with multiple language models
- **Vector Database Integration**: High-performance similarity search and retrieval
- **Model fine-tuning & training**: Fine-tuning workflows, training pipelines, and evaluation for domain-specific models

#### Intelligence Features

- **Content Understanding**: Extract insights from unstructured media
- **Entity Recognition**: Identify people, places, objects, and concepts
- **Sentiment Analysis**: Understand emotional context in content
- **Topic Modeling**: Automatic categorization and clustering
- **Temporal Analysis**: Track content evolution over time

#### Enterprise Ready

- **Scalable Architecture**: Kubernetes-native deployment
- **API-First Design**: RESTful APIs for seamless integration
- **Security**: Enterprise-grade authentication and authorization
- **Monitoring**: Built-in observability and logging
- **Extensible**: Plugin architecture for custom processors

For detailed release notes, see [CHANGELOG.md](Aigle/0.5/docs/CHANGELOG.md).

## 📦 Installation

**Prerequisites** (full details, host sizing, and port matrix: [`Aigle/0.5/docs/BUILD.md`](Aigle/0.5/docs/BUILD.md) §1):

- **Software**: Docker Engine 24.0+, Docker Compose v2.20+, Python 3.10+, NVIDIA Container Toolkit on GPU hosts
- **GPU**: NVIDIA driver supporting CUDA 12.8+ (media stack targets sm_120 / Blackwell); 24 GB+ VRAM, 36 GB+ recommended for video processing (InternVL)
- **Inference servers**: an **Ollama** server (port 11434) reachable from the cluster — it may be an existing external server; optionally a **vLLM** OpenAI-compatible server as an alternative LLM backend (vLLM is not bundled)
- **Storage**: an NFSv4 export (module 01 provides a containerized NFS server, or use a native one) mounted by object-storage, AI-ML services, and media workers
- **Network**: all hosts routable with static IPs, synchronized clocks, and firewall openings per the BUILD.md port matrix; single-host evaluation and multi-host production topologies are both supported

```bash
# Clone the repository
git clone https://github.com/DHT-AI-Studio/RAPTOR.git
cd RAPTOR/Aigle/0.5
```

`deploy.sh` at this directory's root is a thin wrapper around `deployment/modules/build.py` — every flag is identical.

**Before the first run:**

1. **Create the `.env` files:**
   ```bash
   bash deploy.sh --init-env     # create every missing .env, fill root's placeholders interactively
   bash deploy.sh --check-env    # verify: catches any <placeholder> still left unfilled
   bash deploy.sh --check-ports  # verify: catches host-port conflicts ahead of time
   ```
   `--init-env` creates every missing `.env` (root + each module) and interactively fills the
   root `.env`'s unfilled `<placeholder>` values (auto-generated secrets, this host's detected
   IP, suggested paths, `[Enter]` to accept each). A few genuinely-your-own-info fields
   (`HF_TOKEN`, `DOCKER_NETWORK`, …) still need typing in by hand. See
   [`docs/BUILD.md` §3](Aigle/0.5/docs/BUILD.md#3-configuration-env) for exactly what it does, the
   manual equivalent, and which values need editing in the root `.env` vs. a module's own local
   `.env`. `--check-env` matters because a genuinely missing required value fails loudly on its
   own, but a placeholder-shaped one just starts the service with a broken credential and fails
   somewhere unrelated.
2. **Build everything first** — recommended, especially for the first run on a new host:
   ```bash
   bash deploy.sh --build-only   # build every module's image, start nothing
   ```
   This confirms every image builds successfully — including module 08's shared GPU base image
   (used by modules 09–12) — before anything actually starts.

See [`Aigle/0.5/docs/BUILD.md`](Aigle/0.5/docs/BUILD.md) for the full configuration reference.

## Development

```bash
cd Aigle/0.5

# Setup (first run only)
bash deploy.sh --init-env             # create .env files, fill root's placeholders interactively

# Start modules
bash deploy.sh                        # start all modules in dependency order
bash deploy.sh -m 05                  # start a single module
bash deploy.sh -m 02,03,04            # start specific modules (comma-separated)
bash deploy.sh --cpu-only             # skip all GPU modules
bash deploy.sh -e 11                  # start all except module 11

# Lifecycle
bash deploy.sh -m 05 --stop           # stop a module (keep volumes)
bash deploy.sh -m 05 --delete         # stop + remove volumes
bash deploy.sh -m 05 --restart        # stop then start

# Build
bash deploy.sh -m 08 --build          # rebuild the shared GPU base image (used by modules 09-12), then start
bash deploy.sh -m 18 --build-only     # rebuild the image only, don't start the container

# Validation
bash deploy.sh --check-ports          # detect host-port conflicts + verify container-port comments
bash deploy.sh --check-env            # find unfilled <placeholder> values in the env file

# Info
bash deploy.sh --list                 # list all modules
bash deploy.sh --status               # show running / stopped status
bash deploy.sh -m 18 --logs           # follow docker compose logs

# Logging
bash deploy.sh -l build.log           # save output to file
```

See [`Aigle/0.5/deployment/README.md`](Aigle/0.5/deployment/README.md) for the full dependency graph and module reference.

## Quick Start

1. Deploy the platform (see [Development](#development) above), then open the API Gateway docs:

   ```bash
   curl -s http://<host_ip>:8012/docs
   ```

2. Log in through SSO to obtain a token (users/groups are managed by the authentication module, Keycloak-backed):

   ```bash
   curl -X POST "http://<host_ip>:8012/api/0.5/sso/login" \
     -H "Content-Type: application/json" \
     -d '{"username": "<user>", "password": "<password>"}'
   ```

3. Upload a media file for automatic AI processing (transcription, OCR, frame description, summary, embeddings, knowledge graph):

   ```bash
   curl -X POST "http://<host_ip>:8012/api/0.5/asset/fileupload_analysis" \
     -H "Authorization: Bearer <token>" \
     -F "file=@/path/to/video.mp4"
   ```

4. Search — video-centric, multi-recall (BM25 + Vector + GraphRAG + TKG) with cross-encoder re-ranking:

   ```bash
   curl -X POST "http://<host_ip>:8012/api/0.5/search/video_search" \
     -H "Authorization: Bearer <token>" \
     -H "Content-Type: application/json" \
     -d '{"query": "OpenAI announcement", "top_k": 5}'
   ```

5. Ask questions over your content with RAG chat:

   ```bash
   curl -X POST "http://<host_ip>:8012/api/0.5/chat/chat" \
     -H "Authorization: Bearer <token>" \
     -H "Content-Type: application/json" \
     -d '{"message": "Summarize the uploaded video"}'
   ```

Or use the **demo frontend** instead of raw APIs:

```bash
cd Aigle/0.5/raptor-demo-frontend
cp .env.example .env        # set API_TARGET / DEMO_PORT
docker compose up -d --build
```

For the complete endpoint list, request/response schemas, and Python client examples, see [`Aigle/0.5/docs/API_REFERENCE.md`](Aigle/0.5/docs/API_REFERENCE.md) and [`Aigle/0.5/raptor_client.py`](Aigle/0.5/raptor_client.py).

## 📚 Documentation

### Available Documentation

- 🧩 **[Module Reference (0.5)](Aigle/0.5/README.md)** - 36-module-ID architecture, deprecated/placeholder modules, service ports
- 🛠️ **[Setup, Build & Configuration Guide (0.5)](Aigle/0.5/docs/BUILD.md)** - Prerequisites, .env configuration, single/multi-host deployment, source maintenance
- 📝 **[API Reference (0.5)](Aigle/0.5/docs/API_REFERENCE.md)** - Complete endpoint documentation with examples, including the A2A `/a2a/query` RAG endpoint
- 🔌 **[MCP Reference (0.5)](Aigle/0.5/docs/MCP_REFERENCE.md)** - Model Context Protocol tool catalog and client-authentication guide
- 📋 **[Known Limitations (0.5)](Aigle/0.5/docs/CHANGELOG.md)** - Accepted gaps and incomplete coverage for this release
- 🚀 **[Quick Start Guide](#quick-start)** - Get started in minutes
- 📖 **[System Design & Architecture](https://github.com/DHT-AI-Studio/RAPTOR/blob/aigle-0.1-0.4-archive/Aigle/0.1/CIE_System_Design_and_Architecture_1.8.pdf)** - High-level system design (Aigle 0.1)
- 🔧 **[Technical Implementation Guide](https://github.com/DHT-AI-Studio/RAPTOR/blob/aigle-0.1-0.4-archive/Aigle/0.1/doc/CIE_System_Technical_Implementation_1.2.pdf)** - Detailed implementation (Aigle 0.1)
- 📋 **[CHANGELOG](MAIN_DOCUMENTATION/CHANGELOG.md)** - Version history and updates

### Earlier Releases

`main` holds only the current release (`Aigle/0.5/`). Earlier releases are unsupported (see [SECURITY.md](COMMUNITY_GUIDELINES/SECURITY.md)) and are kept as tags:

| Release | Tag |
|---|---|
| Aigle 0.1 | [`v0.1`](https://github.com/DHT-AI-Studio/RAPTOR/tree/v0.1/Aigle/0.1) |
| Aigle 0.2 | [`v0.2`](https://github.com/DHT-AI-Studio/RAPTOR/tree/v0.2/Aigle/0.2) |
| Aigle 0.3 | [`v0.3`](https://github.com/DHT-AI-Studio/RAPTOR/tree/v0.3/Aigle/0.3) |
| Aigle 0.4 | [`v0.4`](https://github.com/DHT-AI-Studio/RAPTOR/tree/v0.4/Aigle/0.4) |

Each tag is the release as published. Fixes made to the old folders after their release are in tag [`aigle-0.1-0.4-archive`](https://github.com/DHT-AI-Studio/RAPTOR/tree/aigle-0.1-0.4-archive/Aigle), the last state of `main` before the folders were removed.

### Additional Resources

- **GitHub Wiki** (Coming soon) - Tutorials, guides, and best practices
- **API Reference** (Coming soon) - Complete API documentation
- **Video Tutorials** (Coming soon) - Step-by-step video guides
- **Examples Repository** (Coming soon) - Sample projects and use cases

## 🛠️ Built With

RAPTOR leverages cutting-edge technologies:

**AI & Machine Learning:**
- 🤖 Large Language Models (LLM) - Multi-provider support
- 🧠 LangChain - LLM orchestration framework
- 🔍 Qdrant - High-performance vector database
- 📊 MLflow - ML lifecycle management
- 🎯 Sentence Transformers - Text embeddings

**Backend & Infrastructure:**
- ⚡ FastAPI - Modern Python web framework
- 🐍 Python 3.8+ - Core programming language
- 🐳 Docker & Docker Compose - Containerization
- ☸️ Kubernetes - Container orchestration (v1.0+)
- 📨 Apache Kafka - Event streaming platform
- 💾 Redis Cluster - High-performance caching

**Processing & Analysis:**
- 🎥 FFmpeg - Video/audio processing
- 🔊 Whisper - Speech recognition
- 🖼️ OpenCV - Computer vision
- 📄 PyPDF2, python-docx - Document processing
- 🎵 Librosa - Audio analysis

**Observability:**
- 📊 Prometheus - Metrics collection
- 📈 Grafana - Metrics visualization
- 🔍 ELK Stack - Logging (roadmap)

## 🌐 Community & Support

<p align="center">
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/issues">
    <img src="https://img.shields.io/github/issues/DHT-AI-Studio/RAPTOR" alt="GitHub Issues">
  </a>
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/pulls">
    <img src="https://img.shields.io/github/issues-pr/DHT-AI-Studio/RAPTOR" alt="GitHub Pull Requests">
  </a>
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/graphs/contributors">
    <img src="https://img.shields.io/github/contributors/DHT-AI-Studio/RAPTOR" alt="Contributors">
  </a>
  <a href="https://github.com/DHT-AI-Studio/RAPTOR/commits/main">
    <img src="https://img.shields.io/github/last-commit/DHT-AI-Studio/RAPTOR" alt="Last Commit">
  </a>
</p>

We value your feedback and encourage community participation!

### 🐛 Reporting Issues & Feature Requests

Please use [GitHub Issues](https://github.com/DHT-AI-Studio/RAPTOR/issues) to:

- 🐛 Report bugs
- ✨ Request new features
- ❓ Ask questions
- 💡 Share suggestions

**Before opening an issue:**
- Check existing issues to avoid duplicates
- Use issue templates when available
- Provide detailed information and steps to reproduce

### 📱 Stay Connected

Join our community on multiple platforms:

<p align="left">
  <a href="https://t.me/dhtsupport">
    <img src="https://img.shields.io/badge/Telegram-@dhtsupport-blue?logo=telegram" alt="Telegram">
  </a>
  <a href="https://www.instagram.com/DHT.Ai">
    <img src="https://img.shields.io/badge/Instagram-@DHT.Ai-E4405F?logo=instagram&logoColor=white" alt="Instagram">
  </a>
  <a href="https://x.com/dhtsolution2018">
    <img src="https://img.shields.io/badge/X-@dhtsolution2018-000000?logo=x&logoColor=white" alt="X">
  </a>
  <a href="https://dhtsolution.com/">
    <img src="https://img.shields.io/badge/Website-dhtsolution.com-green" alt="Website">
  </a>
</p>

**Follow us for updates, announcements, and community discussions!**

**Coming soon:** Discord server, LinkedIn group, and monthly community calls!

### 💬 Get Help

- 📖 Check our [Documentation](#-documentation) first
- 🔍 Browse [closed issues](https://github.com/DHT-AI-Studio/RAPTOR/issues?q=is%3Aissue+is%3Aclosed) for solutions
- 💭 Start a [Discussion](https://github.com/DHT-AI-Studio/RAPTOR/discussions) for questions
- 📧 Email us through [dhtsolution.com](https://dhtsolution.com/)

We'll post updates, respond to questions, and collaborate with users across these platforms!

## 🤝 Contributing

We welcome contributions from the community! Please read our [CONTRIBUTING.md](COMMUNITY_GUIDELINES/CONTRIBUTING.md) guide to get started.

### How to Contribute

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

Please read our [Code of Conduct](COMMUNITY_GUIDELINES/CODE_OF_CONDUCT.md) before contributing.

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

```
Copyright 2025 DHT Taiwan Team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## 🙏 Acknowledgments

RAPTOR is developed and maintained by the **DHT Taiwan Team**.

**About DHT Solutions**

DHT Solutions is a technology company specializing in AI and software development solutions. Learn more at [https://dhtsolution.com/](https://dhtsolution.com/).

## 👥 Development Team

Meet the talented developers behind RAPTOR:

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/titanh">
        <img src="https://github.com/titanh.png" width="65px;" alt="titanh"/><br />
        <sub><b>titanh</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Cing-dht">
        <img src="https://github.com/Cing-dht.png" width="65px;" alt="Cing-dht"/><br />
        <sub><b>Cing-dht</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/fungdht">
        <img src="https://github.com/fungdht.png" width="65px;" alt="fungdht"/><br />
        <sub><b>fungdht</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/GeorgeDHT">
        <img src="https://github.com/GeorgeDHT.png" width="65px;" alt="GeorgeDHT"/><br />
        <sub><b>GeorgeDHT</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/NelsonYou1026">
        <img src="https://github.com/NelsonYou1026.png" width="65px;" alt="NelsonYou1026"/><br />
        <sub><b>NelsonYou1026</b></sub>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/tianyu0223">
        <img src="https://github.com/tianyu0223.png" width="65px;" alt="tianyu0223"/><br />
        <sub><b>tianyu0223</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Robertdht">
        <img src="https://github.com/Robertdht.png" width="65px;" alt="Robertdht"/><br />
        <sub><b>Robertdht</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/QuinnChueh">
        <img src="https://github.com/QuinnChueh.png" width="65px;" alt="QuinnChueh"/><br />
        <sub><b>QuinnChueh</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Matthew20040407">
        <img src="https://github.com/Matthew20040407.png" width="65px;" alt="Matthew20040407"/><br />
        <sub><b>Matthew20040407</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/minnie-dhtsolution">
        <img src="https://github.com/minnie-dhtsolution.png" width="65px;" alt="minnie-dhtsolution"/><br />
        <sub><b>minnie-dhtsolution</b></sub>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/lunar8386">
        <img src="https://github.com/lunar8386.png" width="65px;" alt="lunar8386"/><br />
        <sub><b>lunar8386</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Joe-DHT">
        <img src="https://github.com/Joe-DHT.png" width="65px;" alt="Joe-DHT"/><br />
        <sub><b>Joe-DHT</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/benjamin-dhtsolution">
        <img src="https://github.com/benjamin-dhtsolution.png" width="65px;" alt="benjamin-dhtsolution"/><br />
        <sub><b>benjamin-dhtsolution</b></sub>
      </a>
    </td>
  </tr>
</table>

## 🗺️ Future Development Roadmap

The following features are planned for upcoming releases to transform RAPTOR into a production-ready, enterprise-grade platform:

### **1. Advanced Video Understanding (v0.3 — ✅ delivered)**

- Implement temporal reasoning models for event sequences
- Add action recognition and activity detection
- Build scene relationship graphs
- Create timeline-based navigation interface
- *Note: Docker Compose deployment won't scale to production needs*

### **2. Content Moderation & Compliance (v0.5 — ✅ mostly delivered)**

- Content moderation models (Llama Guard 3 / Granite Guardian / GPT-OSS-Safeguard) — delivered in v0.4
- Automated flagging system — delivered (module 23's moderation-flag workflow)
- GDPR/CCPA compliance workflows — delivered (module 33: erasure, export, DSAR, consent, retention, legal hold)
- Comprehensive audit reporting — delivered (module 23's violation audit log, module 33's audit log)
- *Guardrail policy enforcement: the gRPC interceptor is delivered in v0.5.1; MCP memory-write, memory-retrieve and temporal tools are not screened yet — see [`Aigle/0.5/docs/CHANGELOG.md`](Aigle/0.5/docs/CHANGELOG.md)*

### **3. Graph database & GraphRAG (v0.3 — ✅ delivered)**

- Graph-native storage and retrieval augmented generation on graph structure

### **4. Agents & interoperability (v0.3 — ✅ delivered)**

- Multi-agent workflows, agent-to-agent coordination, **JSON-RPC** communication, and self-learning / self-tuning agent behavior

### **5. Temporal model & temporal knowledge graph (v0.3 — ✅ delivered)**

- Time-aware models and knowledge graphs for evolving facts and sequences

### **6. BM25 RAG & BM25 search (v0.3 — ✅ delivered)**

- Hybrid and keyword-first retrieval with BM25 alongside semantic RAG

### **7. Contextual embedding (v0.3 — ✅ delivered)**

- Embeddings that preserve richer context for retrieval and downstream reasoning

### **8. AI LLM Interface - MCP Integration (v0.4 — ✅ delivered)**

Implement **Model Context Protocol (MCP)** interfaces for core services:

- Document Processing
- Video Analysis
- Audio Processing
- Image Analysis
- Semantic Search
- Vector Database queries
- Model Management
- MCP Prompts

### **9. Memory Services (v0.4 — ✅ delivered)**

- **Persistent memory**: Stores complete per-user and per-session histories beyond Redis limits
- **Two-tier architecture**: Uses Redis for speed and MemVID for durable storage
- **Semantic retrieval**: Combines BM25, vector search, timelines, and context merging
- **Multimodal memory**: Indexes video, audio, images, and documents using searchable embeddings
- **Service APIs**: Support memory CRUD, search, export, statistics, and secure deletion
- **Application integration**: Enables cross-session continuity, preference recall, entity tracking, and knowledge reuse

### **10. Personal Database Service (v0.4 — ✅ delivered)**

- ArcadeDB replaces Neo4j, Qdrant, and OpenSearch, providing unified multi-model storage and efficient retrieval
- Physically isolated per-user databases guarantee independent data privacy, seamless backups, exports, and deletions
- ArcadeDB manages lifecycles securely through gateway authentication
- Kafka asynchronously routes worker outputs into user-specific ArcadeDB databases through dedicated event topics
- Redis actively prevents duplicate indexing while Module 07 generates necessary embeddings for records
- Unified native SQL efficiently combines vector similarity, BM25 text, and complex graph traversals
- The platform natively supports comprehensive temporal knowledge graphs and advanced GraphRAG query execution

### **11. Real-time audio processing (v0.5 — ✅ delivered)**

- Low-latency WebSocket and gRPC voice chat: streaming VAD, speech-to-text, text-to-speech, barge-in, and disconnect/resume (module 34)

### **12. Guardrail Service (v0.4 — ✅ delivered)**

- Guardrail (module 23) sits in front of LLM inference, ready to check inputs/outputs against configurable safety policies
- Ships with pluggable guard-model classification (Llama Guard 3 / Granite Guardian / GPT-OSS-Safeguard) plus a separate regex/detector-based policy engine and LLM-judged policy checks
- Administrators can define, upload, and activate custom safety policies stored securely within PostgreSQL, with violation audit logging
- Redis-backed toggles let administrators enable/disable the whole system, or individual policies, without redeployment
- **Disabled by default**: today's production traffic (Modules 07/13) only exercises the policy-free guard-model check — no policy has been activated yet

### **13. gRPC API Interface (v0.5 — ✅ delivered)**

- New gRPC gateway (module 36) optimizing backend communication and media streaming operations
- A strictly versioned protobuf contract handles search, asset transfer, and job tracking
- `StreamVideoSegment` transcodes or range-streams media for immediate client playback (its `video_id` source is permanently unimplemented this release)
- gRPC interceptors enforce authentication, authorization, and a per-user stream limit, and guarantee constant memory during large transfers
- A handful of RPCs (`GetAsset`, `Chat`, `GetJobStatus`, `StreamVideo`) are permanently `UNIMPLEMENTED` this release, each with a current replacement — see [`Aigle/0.5/docs/CHANGELOG.md`](Aigle/0.5/docs/CHANGELOG.md) for the full list

### **14. Kubernetes Production Deployment (v1.0)**

- Production-ready Kubernetes deployment with Helm charts
- Automated horizontal and vertical scaling
- Service mesh integration for resilience
- Multi-environment support (dev/staging/prod)
- *Critical: Docker Compose is not suitable for production scale*

### **15. Centralized Logging & Observability (v1.0)**

- Deploy ELK Stack (Elasticsearch, Logstash, Kibana)
- Configure log shipping from all 30+ services
- Centralized log aggregation and retention
- Advanced log search and analytics
- Distributed tracing integration

### Release Timeline

| Version    | Target    | Focus                       | Key Features                                                                            |
| ---------- | --------- | --------------------------- | --------------------------------------------------------------------------------------- |
| **v0.3**   | June 2026 ✅ | AI enhancement & retrieval  | Advanced video, Graph DB & GraphRAG, Agents/JSON-RPC, temporal KG, BM25, contextual embeddings — **Delivered** |
| **v0.4**   | Aug 2026 ✅ | LLM interoperability & memory | MCP integration across core services, persistent session-based multimodal memory, per-user isolated multi-model databases with hybrid/graph/temporal search, Guardrail content moderation, Benchmark scoring service — **Delivered** |
| **v0.5**   | Nov 2026 ✅ | Interfaces, media & compliance | gRPC gateway, real-time audio processing, GDPR/CCPA privacy compliance, split-out LLM inference service, ARM64/GB10 support — **Delivered** |
| **v0.5.1** | Dec 2026 ✅ | Maintenance release        | Backup/restore/rollback tools, guardrail at all six entry points, faster speech recognition, tracing — **Delivered** |
| **v1.0**   | Q4 2026   | Production ready            | Kubernetes, ELK Stack, 99.9% SLA                                                       |

**Current Status**: Aigle 0.5.1 (Community Beta) - December 2026 ✅  
**Next Milestone**: v1.0 (Q4 2026)  
**Production Target**: v1.0 in Q4 2026

---

**Made with ❤️ by the DHT Taiwan Team**

For business inquiries: [https://dhtsolution.com/](https://dhtsolution.com/)
