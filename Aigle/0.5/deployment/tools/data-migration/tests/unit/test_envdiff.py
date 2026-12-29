import json

from app import __main__ as cli
from app.envdiff import diff, parse_env


def test_parse_handles_quotes_comments_and_export():
    env = parse_env("# c\nexport A=1\nB='two words'\nC=3 # note\nD=\"x#y\"\nbad line\n")
    assert env == {"A": "1", "B": "two words", "C": "3", "D": "x#y"}


def test_diff_names_keys_and_flags_reused_secrets():
    d = diff({"A": "1", "B": "2", "DB_PASSWORD": "same", "OLD": "x"},
             {"A": "1", "B": "3", "DB_PASSWORD": "same", "NEW": "y"})
    assert d["only_in_source"] == ["OLD"] and d["only_in_target"] == ["NEW"]
    assert d["changed"] == ["B"] and d["secrets_reused"] == ["DB_PASSWORD"]


def test_the_command_never_prints_values(tmp_path, capsys):
    (tmp_path / "a.env").write_text("TOKEN=abc123\nURL=http://old\n")
    (tmp_path / "b.env").write_text("TOKEN=abc123\nURL=http://new\n")
    code = cli.main(["config-diff", str(tmp_path / "a.env"), str(tmp_path / "b.env")])
    out = capsys.readouterr().out
    assert code == 2 and "abc123" not in out and "http://" not in out
    assert json.loads(out)["secrets_reused"] == ["TOKEN"]


def test_a_reused_dsn_or_url_with_a_password_is_a_reused_secret():
    same = {"DATABASE_DSN": "host=db", "PG_URL": "postgres://u:p@db/x", "REDIS_URL": "redis://:pw@redis:6379/0",  # trufflehog:ignore
            "SESSION_COOKIE_NAME": "s", "SITE_URL": "http://x"}
    assert diff(same, dict(same))["secrets_reused"] == ["DATABASE_DSN", "PG_URL", "REDIS_URL", "SESSION_COOKIE_NAME"]
