"""Partial changes of settings: JSON merge patch and differences.

A change is sent as a JSON merge patch (RFC 7396): only the fields that
change, nested like the settings; ``None`` (JSON ``null``) removes a field,
which then falls back to its default.

Example:
    >>> merge_patch({"a": {"b": 1, "c": 2}}, {"a": {"b": 5, "c": None}})
    {'a': {'b': 5}}
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


def merge_patch(target: Any, patch: Any) -> Any:
    """Apply a JSON merge patch (RFC 7396).

    Args:
        target: The document to change; it is not modified.
        patch: The change. A mapping is merged key by key, ``None`` values
            remove keys; any other value replaces the target.

    Returns:
        The changed document.
    """
    if not isinstance(patch, Mapping):
        return copy.deepcopy(patch)
    result = copy.deepcopy(dict(target)) if isinstance(target, Mapping) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = merge_patch(result.get(key), value)
    return result


@dataclass(frozen=True)
class SettingsChange:
    """One changed value between two settings documents.

    Attributes:
        path: Dotted path, e.g. ``"digesters.F1.T_ad"``.
        old: Previous value; ``None`` if the field did not exist.
        new: New value; ``None`` if the field was removed.
    """

    path: str
    old: Any
    new: Any

    def __str__(self) -> str:
        """Return the change as ``path: old -> new``."""
        return f"{self.path}: {self.old!r} -> {self.new!r}"


_MISSING = object()


def settings_diff(old: Mapping[str, Any], new: Mapping[str, Any], prefix: str = "") -> list[SettingsChange]:
    """List the values that differ between two settings documents.

    Args:
        old: Previous document.
        new: New document.
        prefix: Path of the documents inside a larger one.

    Returns:
        The changes, sorted by path.
    """
    changes: list[SettingsChange] = []
    for key in sorted(set(old) | set(new), key=str):
        path = f"{prefix}{key}"
        a, b = old.get(key, _MISSING), new.get(key, _MISSING)
        if isinstance(a, Mapping) and (isinstance(b, Mapping) or b is _MISSING):
            changes += settings_diff(a, {} if b is _MISSING else b, prefix=f"{path}.")
        elif isinstance(b, Mapping) and a is _MISSING:
            changes += settings_diff({}, b, prefix=f"{path}.")
        elif a != b:
            changes.append(SettingsChange(path, None if a is _MISSING else a, None if b is _MISSING else b))
    return changes


__all__ = ["SettingsChange", "merge_patch", "settings_diff"]
