from app.config import load


def test_a_blank_port_falls_back_to_the_default():
    ep = load({"SRC_PG_HOST": "h", "SRC_PG_PORT": ""})
    assert ep.src_pg is not None and ep.src_pg.port == 5432


def test_a_malformed_port_names_the_variable():
    try:
        load({"SRC_PG_HOST": "h", "SRC_PG_PORT": "abc"})
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "SRC_PG_PORT" in str(exc)


def test_a_malformed_timeout_names_the_variable():
    try:
        load({"ROLLBACK_HTTP_TIMEOUT": "120s"})
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "ROLLBACK_HTTP_TIMEOUT" in str(exc)


def test_same_targets_names_every_store_whose_dst_is_the_src():
    # a one-host rehearsal differs by a port only: a typo would write v0.4 shape into v0.5
    from app.config import load, same_targets
    env = {"SRC_ARCADEDB_URL": "http://localhost:2480", "DST_ARCADEDB_URL": "http://LOCALHOST:2480/",
           "SRC_PG_HOST": "db", "SRC_PG_PORT": "5432", "DST_PG_HOST": "db", "DST_PG_PORT": "5433",
           "SRC_REDIS_URL": "redis://r:6379/0", "DST_REDIS_URL": "redis://r:6379/0",
           "SRC_MEMVID_ROOT": "/data/mem", "DST_MEMVID_ROOT": "/data/mem/",
           "SRC_LAKEFS_URL": "http://l:8000", "DST_LAKEFS_URL": "http://l:8000"}
    assert same_targets(load(env)) == ["ARCADEDB_URL", "REDIS_URL", "MEMVID_ROOT", "LAKEFS_URL + LAKEFS_REPOSITORY"]


def test_same_targets_is_empty_for_distinct_stores():
    from app.config import load, same_targets
    env = {"SRC_ARCADEDB_URL": "http://h:2480", "DST_ARCADEDB_URL": "http://h:12480",
           "SRC_REDIS_URL": "redis://r:6379/0", "DST_REDIS_URL": "redis://r:6379/1"}
    assert same_targets(load(env)) == []


def test_same_targets_sees_through_two_spellings_of_one_store():
    # regression: redis://h:6379 vs redis://h:6379/0, localhost vs 127.0.0.1 passed the guard
    from app.config import _host, _netloc
    assert _netloc("redis://h:6379") == _netloc("redis://h:6379/0") == _netloc("redis://h/")
    assert _netloc("redis://h:6379/1") != _netloc("redis://h:6379/0")
    assert _netloc("http://localhost:2480") == _netloc("http://127.0.0.1:2480")
    assert _host("LOCALHOST") == _host("::1") == "loopback"
