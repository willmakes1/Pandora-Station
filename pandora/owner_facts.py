"""Owner-approved factual claims. Legacy categories remain readable for draft verification."""
from __future__ import annotations

import json
from pathlib import Path
import unicodedata
from urllib.parse import urlsplit

from . import config


CATEGORIES = {
    "services": "Services",
    "prices": "Prices",
    "payment_methods": "Payment methods",
    "payment_links": "Payment links",
    "contacts": "Contact details",
    "testimonials": "Testimonials",
}
FILENAME = "owner_facts.json"
MAX_FACTS = 16
MAX_CHARS = 400


def catalog_root(memory):
    owned = getattr(memory, "_owned_data_root", None)
    if owned is not None:
        return Path(owned)
    directory = Path(memory.path).parent
    return directory.parent if directory.name == "memory" else directory


def _empty():
    return {name: [] for name in CATEGORIES}


def _validate_facts(facts):
    if not isinstance(facts, dict) or facts.keys() != CATEGORIES.keys():
        raise ValueError("The catalog must contain each of the six fact categories.")
    clean = {}
    for category, label in CATEGORIES.items():
        rows = facts[category]
        if not isinstance(rows, list) or len(rows) > MAX_FACTS:
            raise ValueError(f"{label} allows up to {MAX_FACTS} entries.")
        checked = []
        for entry in rows:
            if (not isinstance(entry, str) or not entry.strip() or len(entry) > MAX_CHARS
                    or any(unicodedata.category(c) in {"Cc", "Cs", "Zl", "Zp"} for c in entry)):
                raise ValueError(f"Each entry in {label} must be a single line of 1–{MAX_CHARS} characters.")
            entry = entry.strip()
            if category == "payment_links":
                try:
                    url = urlsplit(entry)
                    valid = (url.scheme == "https" and url.hostname and url.username is None
                             and url.password is None and not any(c.isspace() or c == chr(92) for c in entry))
                    _ = url.port
                except ValueError:
                    valid = False
                if not valid:
                    raise ValueError("Enter each payment link as a full HTTPS URL without credentials.")
            if entry in checked:
                raise ValueError(f"Remove the duplicate entry in {label}.")
            checked.append(entry)
        clean[category] = checked
    return clean


def _read(path):
    try:
        with path.open("rb") as source:
            payload = source.read(200_001)
    except FileNotFoundError:
        return 0, _empty()
    if len(payload) > 200_000:
        raise ValueError("The approved facts catalog exceeds its size limit.")
    row = json.loads(payload.decode("utf-8"))
    if (not isinstance(row, dict) or set(row) != {"schema_version", "revision", "facts"}
            or type(row["schema_version"]) is not int or row["schema_version"] != 1
            or type(row["revision"]) is not int or row["revision"] < 1):
        raise ValueError("The approved facts catalog has an invalid format.")
    return row["revision"], _validate_facts(row["facts"])


def approved_facts(settings=None, *, data_root=None):
    """Fresh owner evidence. Missing and unreadable catalogs never approve claims."""
    path = Path(config.DATA if data_root is None else data_root) / FILENAME
    result = {
        "schema_version": 1, "source": "owner_approved_catalog", "availability": "available",
    }
    try:
        revision, facts = _read(path)
    except (OSError, ValueError, RecursionError):
        revision, facts = 0, _empty()
        result["availability"] = "unavailable"
    return {**result, "revision": revision, "facts": facts}


def commercial_facts(settings=None, *, data_root=None):
    """Legacy Python API; retained for saved integrations, never adds wallet data."""
    return approved_facts(settings, data_root=data_root)


def save_owner_facts(facts, *, expected_revision, data_root=None):
    """Commit an entire owner edit from the local settings UI. No agent tool wraps this function."""
    from PyQt6.QtCore import QLockFile

    checked = _validate_facts(facts)
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("Saving requires the revision that was opened.")
    path = Path(config.DATA if data_root is None else data_root) / FILENAME
    path.parent.mkdir(exist_ok=True, parents=True)
    lock = QLockFile(str(path.with_suffix(".lock")))
    if not lock.tryLock(1000):
        raise ValueError("Another owner edit is saving. Try again.")
    try:
        revision, old = _read(path)
        if revision != expected_revision:
            raise ValueError("The catalog changed in another window. Reopen Approved facts to load the latest version.")
        if checked != old:
            revision += 1
            config.atomic_json(path, {"schema_version": 1, "revision": revision, "facts": checked})
        return revision
    finally:
        lock.unlock()
