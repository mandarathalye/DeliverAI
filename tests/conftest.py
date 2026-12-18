"""Ensure repository-root modules are importable during pytest collection.

Some hosted pytest environments place only the tests directory on sys.path.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
