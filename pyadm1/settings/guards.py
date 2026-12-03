"""Guard limits: bounds that settings changed through an API must keep.

The rules are written in a YAML file, nested like the settings, with a rule
(``ge``, ``le`` or ``fixed``) at every leaf::

    digesters:
      "*":
        T_ad: {ge: 293.15, le: 333.15, status: proposed, reason: "Mesophilic or thermophilic"}

A ``*`` segment matches any key, e.g. every digester. The paths a rule is
written against are the ``rule_path`` values of the settings'
:meth:`~pyadm1.settings.SettingsModel.guard_view`; by default these are the
paths of the settings document. :class:`~pyadm1.settings.SettingsService`
checks every version against the guards; a service above has no way to change
the file, a developer has.

Example:
    >>> guards = Guards.from_mapping({"digesters": {"*": {"T_ad": {"le": 333.15}}}})
    >>> guards.check(settings)
    []
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .base import SettingsModel

#: Keys a rule may have; a mapping with only these keys is a rule, not a group.
RULE_KEYS = frozenset({"ge", "le", "fixed", "status", "reason"})


class GuardRule(BaseModel):
    """Bound on one setting.

    Attributes:
        ge: The value must be at least this.
        le: The value must be at most this.
        fixed: The value must equal this.
        status: ``"proposed"`` until the rule has been discussed, then ``"agreed"``.
        reason: Why the rule exists.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    ge: float | None = None
    le: float | None = None
    fixed: Any = None
    status: Literal["proposed", "agreed"] = "proposed"
    reason: str = ""

    @model_validator(mode="after")
    def _check(self) -> GuardRule:
        """Require at least one bound and a consistent ``ge``/``le`` pair."""
        if self.ge is None and self.le is None and self.fixed is None:
            raise ValueError("a guard rule needs ge, le or fixed")
        if self.ge is not None and self.le is not None and self.ge > self.le:
            raise ValueError(f"ge {self.ge} exceeds le {self.le}")
        return self

    def violation(self, value: Any, unbounded: float | None = None) -> str | None:
        """Check one value.

        Args:
            value: The setting.
            unbounded: Value that stands for a missing (``None``) bound, e.g.
                ``-inf`` for a lower limit bound.

        Returns:
            A message if the rule is broken, otherwise ``None``.
        """
        if self.fixed is not None:
            return None if value == self.fixed else f"must be {self.fixed!r}, got {value!r}"
        if value is None:
            if unbounded is None:
                return None
            value = unbounded
        try:
            number = float(value)
        except (TypeError, ValueError):
            return f"must be a number, got {value!r}"
        if self.ge is not None and not number >= self.ge:
            return f"must be >= {self.ge:g}, got {_show(value)}"
        if self.le is not None and not number <= self.le:
            return f"must be <= {self.le:g}, got {_show(value)}"
        return None


def _show(value: Any) -> str:
    """Readable value; an infinite one is a missing bound."""
    return "no bound" if isinstance(value, float) and math.isinf(value) else repr(value)


@dataclass(frozen=True)
class GuardViolation:
    """A setting outside its guard.

    Attributes:
        path: Where the setting is, e.g. ``"digesters.F1.T_ad"``.
        message: What is wrong.
        rule: The broken rule.
    """

    path: str
    message: str
    rule: GuardRule

    def __str__(self) -> str:
        """Return the violation as one readable line with status and reason."""
        return f"{self.path}: {self.message} (guard, {self.rule.status}: {self.rule.reason})"


def _is_rule(value: Any) -> bool:
    """Return whether ``value`` is a guard rule mapping rather than a nested group."""
    return isinstance(value, Mapping) and bool(value) and set(value) <= RULE_KEYS and bool(set(value) & {"ge", "le", "fixed"})


def flatten_rules(nested: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Turn a nested rule file into ``{rule_path: rule}``.

    Args:
        nested: The file content; groups are mappings, rules are leaves.
        prefix: Path of the mapping inside a larger one.

    Returns:
        Rules keyed by their dotted path.

    Raises:
        ValueError: For a leaf that is neither a group nor a rule.
    """
    out: dict[str, Any] = {}
    for key, value in nested.items():
        path = f"{prefix}{key}"
        if _is_rule(value):
            out[path] = value
        elif isinstance(value, Mapping):
            out.update(flatten_rules(value, prefix=f"{path}."))
        else:
            raise ValueError(f"guard '{path}': expected a rule (ge, le, fixed) or a group, got {value!r}")
    return out


def path_matches(rule_path: str, path: str) -> bool:
    """Whether a rule path, possibly with ``*`` segments, matches a value path."""
    rule_parts, parts = rule_path.split("."), path.split(".")
    return len(rule_parts) == len(parts) and all(r in ("*", p) for r, p in zip(rule_parts, parts))


class Guards(BaseModel):
    """All guard rules of a package, keyed by rule path.

    Attributes:
        rules: ``{rule_path: rule}``; a path may contain ``*`` segments.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rules: dict[str, GuardRule] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _accept_nested(cls, data: Any) -> Any:
        """Accept a nested YAML mapping and flatten it to ``rules``."""
        if isinstance(data, Mapping) and set(data) != {"rules"}:
            return {"rules": flatten_rules(data)}
        return data

    @classmethod
    def from_mapping(cls, nested: Mapping[str, Any]) -> Guards:
        """Rules from a nested mapping, as read from the YAML file."""
        return cls.model_validate(nested)

    @classmethod
    def load(cls, path: str | Path) -> Guards:
        """Read guard rules from a YAML file.

        Args:
            path: The file.

        Returns:
            The rules; an empty file gives no rules.
        """
        with open(path, encoding="utf-8") as handle:
            return cls.model_validate(yaml.safe_load(handle) or {})

    @classmethod
    def none(cls) -> Guards:
        """No rules at all, e.g. for tests or studies."""
        return cls()

    def check(self, settings: SettingsModel) -> list[GuardViolation]:
        """Check settings against every rule.

        Args:
            settings: The settings to check.

        Returns:
            The violations; empty if the settings keep every guard.
        """
        view = settings.guard_view()
        found: list[GuardViolation] = []
        for rule_path, rule in self.rules.items():
            matches = [value for value in view if path_matches(rule_path, value.rule_path)]
            if not matches:
                missing = settings.guard_default(rule_path)
                matches = [missing] if missing is not None else []
            for value in matches:
                message = rule.violation(value.value, unbounded=value.unbounded)
                if message:
                    found.append(GuardViolation(value.path, message, rule))
        return found

    def to_list(self) -> list[dict[str, Any]]:
        """Every rule as a flat record, e.g. to list the open points."""
        return [{"path": path, **rule.model_dump(exclude_none=True)} for path, rule in self.rules.items()]


__all__ = ["RULE_KEYS", "GuardRule", "GuardViolation", "Guards", "flatten_rules", "path_matches"]
