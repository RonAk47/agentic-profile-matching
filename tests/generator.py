"""Import helper for scripts/generate_resumes.py (a script, not a package module)."""

import importlib.util
import sys
from pathlib import Path

_GEN_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_resumes.py"


def load_generator():
    """Import the generator once and reuse it, so its dataclasses keep a single identity."""
    if "generate_resumes" in sys.modules:
        return sys.modules["generate_resumes"]
    spec = importlib.util.spec_from_file_location("generate_resumes", _GEN_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_resumes"] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module
