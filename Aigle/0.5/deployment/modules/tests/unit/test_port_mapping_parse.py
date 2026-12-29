"""CF-3 (VIE01-233): internal services publish "${INTERNAL_BIND_IP:-127.0.0.1}:${PORT_X}:N".
build.py's PORT_* comment check and scripts/check_catalog.py's host-port parser
must still read those three-part mappings (they only understood "host:container")."""

import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

_MODULES = Path(__file__).resolve().parents[2]
_REPO = _MODULES.parents[1]


@pytest.fixture
def builder(monkeypatch, tmp_path):
    path = tmp_path / "build.py"
    path.write_text((_MODULES / "build.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / ".env").write_text("RAPTOR_VERSION=unit-test\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("raptor_test_builder_ports", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def catalog():
    pytest.importorskip("yaml")
    spec = importlib.util.spec_from_file_location("raptor_test_check_catalog", _REPO / "scripts" / "check_catalog.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(tmp_path, *entries):
    body = "services:\n  svc:\n    ports:\n" + "".join(f'      - "{e}"\n' for e in entries)
    body += "    networks:\n      raptor:\n"
    path = tmp_path / "docker-compose.yml"
    path.write_text(body, encoding="utf-8")
    return path


def test_build_reads_plain_host_container_mapping(builder, tmp_path):
    compose = _compose(tmp_path, "${PORT_GUARDRAIL_SERVICE:-8023}:8026")
    assert builder._container_ports_from_compose(compose) == {"PORT_GUARDRAIL_SERVICE": "8026"}


def test_build_drops_a_bind_address_variable(builder, tmp_path):
    compose = _compose(
        tmp_path,
        "${INTERNAL_BIND_IP:-127.0.0.1}:${PORT_GUARDRAIL_SERVICE:-8023}:8026",
        "${INTERNAL_BIND_IP:-127.0.0.1}:${PORT_MEMORY_SERVICE}:8026",
    )
    assert builder._container_ports_from_compose(compose) == {
        "PORT_GUARDRAIL_SERVICE": "8026",
        "PORT_MEMORY_SERVICE": "8026",
    }


def test_build_drops_a_literal_bind_address(builder, tmp_path):
    compose = _compose(tmp_path, "127.0.0.1:${PORT_KEYCLOAK:-8080}:8080")
    assert builder._container_ports_from_compose(compose) == {"PORT_KEYCLOAK": "8080"}


# CF-3 internal modules: every port they publish binds to INTERNAL_BIND_IP. 21 joined in BF05-8
# (8030 and its sub-agents 52001-52006 were published on all interfaces before).
_INTERNAL_MODULES = (
    "21-agent-protocol",
    "23-guardrail-service",
    "25-personal-db-service",
    "26-memory-service",
    "33-privacy-compliance-service",
)


def test_build_real_internal_modules_keep_their_port_comments_checkable(builder):
    """The CF-3 internal modules must stay visible to verify_container_port_comments."""
    expected = {
        "21-agent-protocol": {
            "PORT_AGENT_PROTOCOL": "8030",
            "PORT_VECTOR_AGENT": "52001",
            "PORT_KEYWORD_AGENT": "52002",
            "PORT_GRAPHRAG_AGENT": "52003",
            "PORT_TKG_AGENT": "52004",
            "PORT_RERANKER_AGENT": "52005",
            "PORT_PEOPLE_AGENT": "52006",
        },
        "23-guardrail-service": {"PORT_GUARDRAIL_SERVICE": "8026"},
        "25-personal-db-service": {"PORT_PERSONAL_DB": "8000"},
        "26-memory-service": {"PORT_MEMORY_SERVICE": "8026"},
        "33-privacy-compliance-service": {"PORT_PRIVACY_SERVICE": "8033"},
    }
    for module, ports in expected.items():
        found = builder._container_ports_from_compose(_MODULES / module / "docker-compose.yml")
        for var, port in ports.items():
            assert found.get(var) == port, (module, var)


@pytest.mark.parametrize("module", _INTERNAL_MODULES)
def test_internal_module_publishes_only_on_internal_bind_ip(module):
    """A port published without the INTERNAL_BIND_IP prefix would be reachable from other
    machines again, bypassing the gateway."""
    text = (_MODULES / module / "docker-compose.yml").read_text(encoding="utf-8")
    published = re.findall(r'^\s*-\s*"([^"]*\$\{PORT_\w+[^"]*)"', text, re.MULTILINE)
    assert published, module
    for entry in published:
        assert entry.startswith("${INTERNAL_BIND_IP:-127.0.0.1}:"), (module, entry)


def test_kafka_external_listener_publishes_only_on_internal_bind_ip(builder):
    """19092-19094 have no auth: anyone reaching them can join a consumer group and take its partitions."""
    compose = _MODULES / "05-kafka-cluster" / "docker-compose.yml"
    published = re.findall(r'^\s*-\s*"([^"]*\$\{PORT_KAFKA_BROKER\d[^"]*)"', compose.read_text(encoding="utf-8"), re.MULTILINE)
    assert len(published) == 3
    for entry in published:
        assert entry.startswith("${INTERNAL_BIND_IP:-127.0.0.1}:"), entry
    found = builder._container_ports_from_compose(compose)
    assert {k: found.get(k) for k in ("PORT_KAFKA_BROKER1", "PORT_KAFKA_BROKER2", "PORT_KAFKA_BROKER3")} == {
        "PORT_KAFKA_BROKER1": "19092", "PORT_KAFKA_BROKER2": "19093", "PORT_KAFKA_BROKER3": "19094"}


def test_build_real_gateway_port_stays_checkable_with_its_bind_address(builder):
    """BF05-11 / VIE01-436: the gateway's "${GATEWAY_BIND_ADDR:-0.0.0.0}:${PORT_API_GATEWAY}:8012"
    must still report PORT_API_GATEWAY, not the bind-address variable."""
    found = builder._container_ports_from_compose(_MODULES / "13-api-services" / "docker-compose.yml")
    assert found.get("PORT_API_GATEWAY") == "8012"
    assert "GATEWAY_BIND_ADDR" not in found


@pytest.mark.parametrize(
    ("entry", "host_port"),
    [
        ("8023:8026", 8023),
        ("${GATEWAY_BIND_ADDR:-0.0.0.0}:${PORT_API_GATEWAY:-8012}:8012", 8012),
        ("${PORT_X:-8023}:8026", 8023),
        ("127.0.0.1:8080:8080", 8080),
        ("${INTERNAL_BIND_IP:-127.0.0.1}:${PORT_GUARDRAIL_SERVICE:-8023}:8026", 8023),
        ("${INTERNAL_BIND_IP:-127.0.0.1}:${PORT_MEMORY_SERVICE}:8026", None),  # no default, as before
        ("addr=nfs,nfsvers=4,port=2049", None),
    ],
)
def test_catalog_parse_host_port(catalog, entry, host_port):
    assert catalog.parse_host_port(entry) == host_port


# ── EXPOSE_INTERNAL_PORTS: developer switch back to the pre-CF-3 binding ────

def _set_flag(builder, value):
    env = Path(builder.SCRIPT_DIR) / ".env"
    line = "" if value is None else f"EXPOSE_INTERNAL_PORTS={value}  # comment\n"
    env.write_text(f"RAPTOR_VERSION=unit-test\n{line}INTERNAL_BIND_IP=127.0.0.1\n", encoding="utf-8")


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("EXPOSE_INTERNAL_PORTS", raising=False)
    monkeypatch.delenv("INTERNAL_BIND_IP", raising=False)


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes"])
def test_expose_internal_ports_true_binds_all_interfaces(builder, clean_env, value):
    _set_flag(builder, value)
    assert builder._apply_internal_port_mode() is True
    assert os.environ["INTERNAL_BIND_IP"] == "0.0.0.0"


@pytest.mark.parametrize("value", [None, "false", "0", "no", "maybe"])
def test_expose_internal_ports_false_unset_or_garbage_keeps_cf3_binding(builder, clean_env, value, capsys):
    _set_flag(builder, value)
    assert builder._apply_internal_port_mode() is False
    assert "INTERNAL_BIND_IP" not in os.environ
    assert ("not a boolean" in capsys.readouterr().out) == (value == "maybe")


def test_expose_internal_ports_shell_env_wins_over_env_file(builder, clean_env, monkeypatch):
    _set_flag(builder, "false")
    monkeypatch.setenv("EXPOSE_INTERNAL_PORTS", "true")
    assert builder._apply_internal_port_mode() is True
    assert os.environ["INTERNAL_BIND_IP"] == "0.0.0.0"


def test_env_example_defaults_to_cf3_mode():
    text = (_MODULES / ".env.example").read_text(encoding="utf-8")
    assert "\nEXPOSE_INTERNAL_PORTS=false\n" in text
    assert "\nINTERNAL_BIND_IP=127.0.0.1\n" in text
