import base64
import json
import os
import sys
import time
import urllib.parse
import urllib.request

GRAFANA = os.environ.get("GRAFANA_URL", "http://raptor-grafana:3000")
USER = os.environ.get("GRAFANA_ADMIN_USER", "admin")
PASS = os.environ.get("GRAFANA_ADMIN_PASSWORD", "")
with open(os.environ.get("QUERY_SEED_FILE", "/app/loki-queries.json")) as _f:
    QUERIES = json.load(_f)


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(GRAFANA + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    r.add_header("Authorization",
                 "Basic " + base64.b64encode(f"{USER}:{PASS}".encode()).decode())
    with urllib.request.urlopen(r, timeout=10) as resp:  # nosec B310
        return json.load(resp)


for _ in range(60):
    try:
        req("GET", "/api/health")
        break
    except (OSError, ValueError):
        time.sleep(3)
else:
    sys.exit("grafana never became ready")

DS = {"type": "loki", "uid": "loki"}
seeded = skipped = 0
for q in QUERIES:
    expr = q["expr"]
    found = req("GET", "/api/query-history/?limit=100&sort=desc")
    entries = found.get("result", {}).get("queryHistory") or []
    if any(any(t.get("expr") == expr for t in (e.get("queries") or [])) for e in entries):
        skipped += 1
        continue
    uid = req("POST", "/api/query-history/",
              {"datasourceUid": "loki",
               "queries": [{"refId": "A", "expr": expr, "datasource": DS}]})["result"]["uid"]
    req("PATCH", f"/api/query-history/{uid}", {"comment": q["name"]})
    req("POST", f"/api/query-history/star/{uid}")
    seeded += 1
print(f"query-bootstrap: seeded={seeded} skipped={skipped}")