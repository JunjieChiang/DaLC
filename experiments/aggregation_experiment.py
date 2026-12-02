"""Aggregate original votes on the five real-world datasets."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.run import main

if __name__ == "__main__":
    raise SystemExit(main("main", raw_only=True))
