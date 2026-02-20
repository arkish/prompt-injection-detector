"""Streamlit Community Cloud entry point.

Adds the src/ directory to sys.path so the prompt_guard package is importable
without a full pip install, then loads the dashboard module.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import prompt_guard.dashboard  # noqa: E402, F401
