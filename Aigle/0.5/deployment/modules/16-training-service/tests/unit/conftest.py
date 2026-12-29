import os

# BF05-15: REDIS_PASSWORD is required (no default in src/config.py), and src.config builds
# Settings() on import. Unit tests never reach Redis, so a placeholder is enough here.
os.environ.setdefault("REDIS_PASSWORD", "unit-test-placeholder")
