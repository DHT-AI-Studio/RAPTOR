"""The weekly password-rotation email names which deployment it's from --
several hosts can run the same realm/account names, and without this a
recipient can't tell which deployment's password a given email is for.

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_rotate_passwords_version_tag.py -v
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import app.scripts.rotate_passwords as rp


class _Resp:
    def __init__(self, status_code=204, text=""):
        self.status_code = status_code
        self.text = text


def _patch_keycloak(monkeypatch):
    monkeypatch.setattr(rp.KeycloakMaster, "MasterToken", staticmethod(lambda: "tok"))
    monkeypatch.setattr(rp.KeycloakUser, "get_user_id_by_username", staticmethod(lambda u, r, t: "uid-1"))
    monkeypatch.setattr(rp.KeycloakUser, "set_user_password", staticmethod(lambda uid, pw, r, t: _Resp()))


def test_email_names_the_version_when_set(monkeypatch):
    _patch_keycloak(monkeypatch)
    monkeypatch.setattr(rp, "API_VERSION", "0.5")
    monkeypatch.setattr(rp, "_load_accounts", lambda: [("alice", "alice@example.com")])
    sent = []
    monkeypatch.setattr(rp, "_send", lambda **kw: sent.append(kw))

    failures = rp.rotate_all()

    assert failures == 0
    [call] = sent
    assert "0.5" in call["subject"]
    assert "API 版本：0.5" in call["body"]


def test_email_omits_the_version_line_when_unset(monkeypatch):
    _patch_keycloak(monkeypatch)
    monkeypatch.setattr(rp, "API_VERSION", "")
    monkeypatch.setattr(rp, "_load_accounts", lambda: [("alice", "alice@example.com")])
    sent = []
    monkeypatch.setattr(rp, "_send", lambda **kw: sent.append(kw))

    rp.rotate_all()

    [call] = sent
    assert "API 版本" not in call["body"]
    assert call["subject"] == "RAPTOR 帳號密碼更新通知"
