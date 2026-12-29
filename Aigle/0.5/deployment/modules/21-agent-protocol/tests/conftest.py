import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT.parent / "common"))  # raptor_tracing, copied into the image
