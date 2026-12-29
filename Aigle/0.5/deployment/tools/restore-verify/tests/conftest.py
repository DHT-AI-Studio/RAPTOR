# Make the single-file tool (restore_verify.py, one level up) importable from the
# tests without installing it — the same job data-migration's `app` package does by
# living at the tool root.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
