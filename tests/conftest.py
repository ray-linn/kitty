import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TWIST = ROOT.parent / "twist"
for p in (ROOT, ROOT / "examples"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))