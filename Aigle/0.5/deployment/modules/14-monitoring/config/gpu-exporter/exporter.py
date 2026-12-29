#!/usr/bin/env python3
"""Per-container GPU memory exporter -- nvidia-smi based, DCGM-independent.

On each scrape: read per-process VRAM via nvidia-smi's compute-apps query,
map each host pid to its docker container through /proc/<pid>/cgroup + the
docker API, and render Prometheus text. Host processes are dropped except
Ollama runners, which get their own metrics alongside OLLAMA_HOST's /api/ps. Stdlib only; runs under the nvidia
runtime (the utility capability injects nvidia-smi) with pid: host so host
pids and their cgroups are visible. Also works on unified-memory platforms
where the DCGM FB fields do not exist.
"""
import http.client
import http.server
import json
import os
import re
import socket
import subprocess
import urllib.request

PORT = 9401
DOCKER_SOCK = "/var/run/docker.sock"
PROJECT = os.environ.get("GPU_EXPORTER_PROJECT", "")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "").rstrip("/")
OLLAMA_COMMS = ("ollama", "llama-server")
_OLLAMA_TIMEOUT = 3
_NVIDIA_SMI_TIMEOUT = 10
_DOCKER_TIMEOUT = 5
_CGROUP_DOCKER = re.compile(r"docker-([0-9a-f]{12,64})|/docker/([0-9a-f]{12,64})")


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _nvidia_smi(args):
    out = subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True,
                         timeout=_NVIDIA_SMI_TIMEOUT, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi {args} -> {out.returncode}: {out.stderr.strip()[:200]}")
    return out.stdout


def gpu_indexes():
    """{gpu_uuid: index} from nvidia-smi --query-gpu=index,uuid."""
    mapping = {}
    for line in _nvidia_smi(["--query-gpu=index,uuid", "--format=csv,noheader"]).strip().splitlines():
        idx, uuid = (c.strip() for c in line.split(",", 1))
        mapping[uuid] = idx
    return mapping


def compute_apps():
    """[(gpu_uuid, pid, used_mib)] -- the processes holding a CUDA context."""
    rows = []
    for line in _nvidia_smi(["--query-compute-apps=gpu_uuid,pid,used_memory",
                             "--format=csv,noheader,nounits"]).strip().splitlines():
        parts = [c.strip() for c in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            mib = int(parts[2])
        except ValueError:            # "[Not Supported]" on drivers without per-process VRAM
            continue
        rows.append((parts[0], parts[1], mib))
    return rows


def container_of_pid(pid):
    """(docker container name, compose project) for a host pid, or None when
    it is not one."""
    try:
        with open(f"/proc/{pid}/cgroup", encoding="utf-8") as fh:
            cg = fh.read()
    except OSError:
        return None
    m = _CGROUP_DOCKER.search(cg)
    if not m:
        return None
    cid = m.group(1) or m.group(2)
    try:
        conn = _UnixHTTPConnection(DOCKER_SOCK, _DOCKER_TIMEOUT)
        conn.request("GET", f"/containers/{cid}/json")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        if resp.status == 200:
            info = json.loads(body)
            name = info.get("Name", "").lstrip("/") or cid[:12]
            project = (info.get("Config", {}).get("Labels") or {}).get(
                "com.docker.compose.project", "")
            return name, project
        return cid[:12], ""
    except (OSError, ValueError):
        return cid[:12], ""


def comm_of_pid(pid):
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def build_metrics(apps, indexes, resolver=container_of_pid, project=PROJECT, comm=comm_of_pid):
    """({(container, gpu): [bytes, processes]}, {gpu: [bytes, processes]}) -- containers outside
    project are dropped; host processes count only when they are Ollama runners."""
    agg, ollama = {}, {}
    for uuid, pid, mib in apps:
        gpu = indexes.get(uuid, "?")
        resolved = resolver(pid)
        if resolved is None:
            if comm(pid) not in OLLAMA_COMMS:
                continue
            slot = ollama.setdefault(gpu, [0, 0])
        else:
            name, proj = resolved
            if project and proj != project:
                continue
            slot = agg.setdefault((name, gpu), [0, 0])
        slot[0] += mib * 1024 * 1024
        slot[1] += 1
    return agg, ollama


def ollama_models(host=OLLAMA_HOST):
    """/api/ps models, or None when Ollama is unreachable."""
    if not host.startswith(("http://", "https://")):
        return None
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=_OLLAMA_TIMEOUT) as resp:  # nosec B310 -- scheme checked above
            return json.loads(resp.read()).get("models") or []
    except (OSError, ValueError):
        return None


def _esc(v):
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render(agg, ollama=None, models=None, ollama_configured=False):
    lines = [
        "# HELP container_gpu_memory_bytes VRAM held per container and GPU (nvidia-smi compute-apps).",
        "# TYPE container_gpu_memory_bytes gauge",
        "# HELP container_gpu_processes CUDA-context processes behind the memory figure.",
        "# TYPE container_gpu_processes gauge",
    ]
    for (container, gpu), (b, n) in sorted(agg.items()):
        labels = f'container="{container}",gpu="{gpu}"'
        lines.append(f"container_gpu_memory_bytes{{{labels}}} {b}")
        lines.append(f"container_gpu_processes{{{labels}}} {n}")
    lines += [
        "# HELP ollama_runner_gpu_memory_bytes VRAM held by host Ollama runner processes per GPU (nvidia-smi).",
        "# TYPE ollama_runner_gpu_memory_bytes gauge",
        "# HELP ollama_runner_processes Ollama runner processes per GPU.",
        "# TYPE ollama_runner_processes gauge",
    ]
    for gpu, (b, n) in sorted((ollama or {}).items()):
        lines.append(f'ollama_runner_gpu_memory_bytes{{gpu="{gpu}"}} {b}')
        lines.append(f'ollama_runner_processes{{gpu="{gpu}"}} {n}')
    if ollama_configured:
        lines += [
            "# HELP ollama_up Whether OLLAMA_HOST's /api/ps answered.",
            "# TYPE ollama_up gauge",
            f"ollama_up {0 if models is None else 1}",
            "# HELP ollama_model_loaded A model Ollama has loaded (/api/ps).",
            "# TYPE ollama_model_loaded gauge",
            "# HELP ollama_model_context_length Context length the model was loaded with.",
            "# TYPE ollama_model_context_length gauge",
            "# HELP ollama_model_reported_vram_bytes size_vram as Ollama reports it; undercounts KV cache.",
            "# TYPE ollama_model_reported_vram_bytes gauge",
        ]
        for m in sorted(models or [], key=lambda m: m.get("name", "")):
            labels = f'model="{_esc(m.get("name", ""))}",runner="{_esc(m.get("runner", ""))}"'
            lines.append(f"ollama_model_loaded{{{labels}}} 1")
            lines.append(f"ollama_model_context_length{{{labels}}} {int(m.get('context_length') or 0)}")
            lines.append(f"ollama_model_reported_vram_bytes{{{labels}}} {int(m.get('size_vram') or 0)}")
    return "\n".join(lines) + "\n"


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_response(404)
            self.end_headers()
            return
        try:
            agg, ollama = build_metrics(compute_apps(), gpu_indexes())
            models = ollama_models() if OLLAMA_HOST else None
            body = render(agg, ollama, models, bool(OLLAMA_HOST)).encode()
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            # nvidia-smi missing/hung/unparsable -- report, don't crash
            self.send_response(500)
            self.end_headers()
            self.wfile.write(f"exporter error: {exc}\n".encode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("0.0.0.0", PORT), _Handler).serve_forever()