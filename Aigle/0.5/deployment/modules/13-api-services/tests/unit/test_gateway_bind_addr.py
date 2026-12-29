"""BF05-11 / VIE01-436: the gateway's plain-http port can be limited to the host's loopback.

Behind the TLS entry (06-authentication's "tls" profile) GATEWAY_BIND_ADDR=127.0.0.1 makes other
machines get "connection refused" on plain http; unset, the port is published as before. CI has no
docker, so this reads the file (the resolved values were checked with `docker compose config`:
unset -> host_ip 0.0.0.0, 127.0.0.1 -> host_ip 127.0.0.1).

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_gateway_bind_addr.py -v
"""
import re
from pathlib import Path

MODULE = Path(__file__).resolve().parents[2]


def _gateway_ports():
    lines = (MODULE / "docker-compose.yml").read_text(encoding="utf-8").splitlines()
    start = lines.index("  api-gateway:")
    i = next(i for i in range(start, len(lines)) if lines[i].strip() == "ports:")
    entries = []
    for line in lines[i + 1:]:
        m = re.match(r'\s+- "([^"]+)"', line)
        if not m:
            break
        entries.append(m.group(1))
    return entries


def test_plain_port_is_driven_by_gateway_bind_addr():
    assert _gateway_ports() == ["${GATEWAY_BIND_ADDR:-0.0.0.0}:${PORT_API_GATEWAY:-8012}:8012"]


def test_example_env_files_leave_it_off_by_default():
    # Commented out in both example files: a fresh deployment keeps plain http reachable until the
    # TLS entry is turned on.
    for path in (MODULE / ".env.example", MODULE.parent / ".env.example"):
        text = path.read_text(encoding="utf-8")
        assert "# GATEWAY_BIND_ADDR=127.0.0.1" in text, path
        assert not re.search(r"^GATEWAY_BIND_ADDR=", text, re.MULTILINE), path
