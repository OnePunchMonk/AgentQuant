"""External experiment importers (#48 M1/M2)."""

from .autoresearch import import_autoresearch_trial
from .openevolve import import_openevolve_trial

__all__ = ["import_autoresearch_trial", "import_openevolve_trial"]
