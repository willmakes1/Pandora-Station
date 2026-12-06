"""Local optional integrations; discovery never imports or launches their code."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def kairograph_capabilities():
    from .config import ROOT
    root = ROOT.parent / 'KairoGraph'
    def regular(relative):
        target = root / relative
        try:
            if not target.is_file():
                return False
            for part in (target, *target.parents):
                if part.is_symlink() or (hasattr(part, 'is_junction') and part.is_junction()):
                    return False
                if part == root:
                    break
            return True
        except OSError:
            return False
    return {
        'knowledge': regular(Path('data/knowledge.sqlite3')),
        'email': regular(Path('kairograph/owner_email_bridge.py')) and
                 regular(Path('.venv/Scripts/python.exe')),
    }
