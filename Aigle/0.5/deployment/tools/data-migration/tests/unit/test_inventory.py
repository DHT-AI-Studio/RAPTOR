from pathlib import Path

import yaml
from app import inventory

GDPR_INVENTORY = Path(__file__).resolve().parents[5] / "docs" / "_internal" / "gdpr-data-inventory.yaml"


def test_the_inventory_is_complete_and_valid():
    doc = inventory.load()
    assert inventory.problems(doc) == []


def test_every_store_in_the_gdpr_inventory_is_classified():
    gdpr_ids = {s["id"] for s in yaml.safe_load(GDPR_INVENTORY.read_text(encoding="utf-8"))["stores"]}
    classified = set()
    for s in inventory.load()["stores"]:
        classified.update(s.get("gdpr_inventory_id") or [])
    assert gdpr_ids - classified == set()
    assert classified - gdpr_ids == set()


def test_problems_are_found():
    doc = {"stores": [
        {"id": "a", "decision": "move", "sensitivity": "personal"},
        {"id": "a", "store": "s", "module": "1", "decision": "migrate", "owner": "o", "schema": "x", "volume": "v",
         "sensitivity": "secret", "retention": "r", "downtime": "d", "rationale": "y"},
    ]}
    found = " | ".join(inventory.problems(doc))
    for expected in ("missing", "listed twice", "decision must be", "sensitivity must be", "needs `tooling`"):
        assert expected in found


def test_summary_lists_every_decision():
    lines = inventory.summary(inventory.load())
    assert [x.split()[0] for x in lines] == list(inventory.DECISIONS)


def test_summary_survives_an_entry_without_an_id():
    doc = {"stores": [{"decision": "migrate"}, {"id": "b", "decision": "migrate"}]}
    assert any("#0" in p for p in inventory.problems(doc))
    assert "#0, b" in inventory.summary(doc)[0]
