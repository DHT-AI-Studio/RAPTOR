"""14-monitoring's gpu-exporter: host-process filtering and the Ollama metrics."""

import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "14-monitoring" / "config" / "gpu-exporter" / "exporter.py"


@pytest.fixture
def exp():
    spec = importlib.util.spec_from_file_location("raptor_test_gpu_exporter", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


APPS = [
    ("GPU-a", "10", 1000),  # raptor container
    ("GPU-a", "11", 2000),  # other compose project
    ("GPU-b", "12", 3000),  # host ollama runner
    ("GPU-b", "13", 4000),  # host ollama runner, same card
    ("GPU-a", "14", 500),   # unrelated host process
]
CONTAINERS = {"10": ("raptor-api-0.5", "raptor"), "11": ("vllm", "other")}
COMMS = {"12": "llama-server", "13": "ollama", "14": "python"}


def _build(exp):
    return exp.build_metrics(APPS, {"GPU-a": "0", "GPU-b": "1"}, resolver=CONTAINERS.get,
                             project="raptor", comm=lambda pid: COMMS.get(pid, ""))


def test_only_raptor_containers_and_ollama_runners_are_kept(exp):
    agg, ollama = _build(exp)
    assert agg == {("raptor-api-0.5", "0"): [1000 * 2**20, 1]}
    assert ollama == {"1": [7000 * 2**20, 2]}


def test_render_without_ollama_host_emits_no_ollama_up(exp):
    agg, ollama = _build(exp)
    text = exp.render(agg, ollama)
    assert 'container_gpu_memory_bytes{container="raptor-api-0.5",gpu="0"}' in text
    assert "unmanaged" not in text
    assert f'ollama_runner_gpu_memory_bytes{{gpu="1"}} {7000 * 2**20}' in text
    assert "ollama_up" not in text.replace("# HELP ollama_up", "").replace("# TYPE ollama_up", "")


def test_render_models_and_down_state(exp):
    models = [{"name": 'gemma4:12b', "runner": "llamacpp", "context_length": 262144, "size_vram": 10},
              {"name": 'odd"name', "context_length": None, "size_vram": None}]
    text = exp.render({}, {}, models, ollama_configured=True)
    assert "ollama_up 1" in text
    assert 'ollama_model_loaded{model="gemma4:12b",runner="llamacpp"} 1' in text
    assert 'ollama_model_context_length{model="gemma4:12b",runner="llamacpp"} 262144' in text
    assert 'ollama_model_context_length{model="odd\\"name",runner=""} 0' in text
    assert "ollama_up 0" in exp.render({}, {}, None, ollama_configured=True)


def test_ollama_models_unreachable_returns_none(exp):
    assert exp.ollama_models("http://127.0.0.1:9") is None
    assert exp.ollama_models("file:///etc/passwd") is None
