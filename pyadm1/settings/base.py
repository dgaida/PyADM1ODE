"""Common base of every settings model in the PyADM1ODE packages.

Each package (pyadm1, calibration, estimation, control) keeps the values a user
may change from outside in one Pydantic model derived from
:class:`SettingsModel`. The model validates its values, converts to and from
JSON and provides a JSON schema, so a service above the packages (REST, MCP)
can expose it directly. Objects of the running process (plants, filters,
controllers) are not settings; they are the targets that settings are applied
to with the package's ``apply_settings`` function and read from with
``read_settings``.

Example:
    >>> class MySettings(SettingsModel):
    ...     gain: float = Field(1.0, gt=0, description="Loop gain [-].")
    >>> MySettings.from_document({"gain": 2.0}).to_document()
    {'gain': 2.0}
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

#: Configuration shared by all settings models: unknown fields are rejected, so
#: a typo fails at once, and instances are immutable, so a stored version cannot
#: change under a running service.
STRICT = ConfigDict(extra="forbid", frozen=True)


class SettingsValidationError(ValueError):
    """Settings that are not valid or break a guard.

    Attributes:
        errors: One readable message per problem, with the dotted path of the field.
        guard_violations: The broken guard rules, if any.
    """

    def __init__(self, errors: list[str], guard_violations: list[Any] | None = None) -> None:
        self.errors = errors
        self.guard_violations = guard_violations or []
        super().__init__("Invalid settings:\n" + "\n".join(f"  - {e}" for e in errors))


def validation_messages(exc: ValidationError) -> list[str]:
    """One line per Pydantic error, with the dotted path of the field.

    Args:
        exc: The validation error.

    Returns:
        Messages such as ``"digesters.F1.T_ad: Input should be less than 373.15"``.
    """
    lines = []
    for error in exc.errors():
        path = ".".join(str(part) for part in error["loc"])
        message = error["msg"].removeprefix("Value error, ")
        lines.append(f"{path}: {message}" if path else message)
    return lines


@dataclass(frozen=True)
class GuardValue:
    """One value of the settings as the guard rules see it.

    Attributes:
        rule_path: Path a rule is written against, e.g. ``"limits.digester.pH.min"``.
        path: Where the value is in the settings, used in messages, e.g.
            ``"limits.digesters.F1.pH.min"``. Several values may share a rule path.
        value: The value; ``None`` for a missing one.
        unbounded: What a missing value stands for when a bound is compared,
            e.g. ``-inf`` for a lower limit bound. ``None`` skips the check.
    """

    rule_path: str
    path: str
    value: Any
    unbounded: float | None = None


class SettingsModel(BaseModel):
    """Base of the root settings model of a package.

    Subclasses add fields; every field carries a description, which ends up
    in the JSON schema that a client shows.
    """

    model_config = STRICT

    def to_document(self) -> dict[str, Any]:
        """Complete JSON-compatible representation, as stored in a version."""
        return self.model_dump(mode="json")

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> Any:
        """Build the settings from a JSON-compatible document.

        Args:
            document: The document, e.g. parsed from JSON or YAML.

        Returns:
            The validated settings.

        Raises:
            SettingsValidationError: With one message per invalid field.
        """
        try:
            return cls.model_validate(document)
        except ValidationError as exc:
            raise SettingsValidationError(validation_messages(exc)) from None

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """JSON schema of the settings, for a client to show or validate against."""
        return cls.model_json_schema()

    @classmethod
    def prepare_patch(cls, document: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
        """Adjust the current document before a merge patch is applied.

        The default changes nothing. A package overrides it when one field
        decides the meaning of another, e.g. to reset the parameters of a
        cost function when its name changes.

        Args:
            document: The current settings as a document; may be modified.
            patch: The merge patch that is about to be applied.

        Returns:
            The document the patch is applied to.
        """
        return document

    def guard_view(self) -> list[GuardValue]:
        """The values that guard rules are checked against.

        The default flattens the document: every leaf becomes a
        :class:`GuardValue` whose rule path equals its path. A package
        overrides it when rules should apply to derived values, e.g. to the
        merged limits of every digester.
        """
        return [GuardValue(path, path, value) for path, value in flatten(self.to_document())]

    def guard_default(self, rule_path: str) -> GuardValue | None:
        """The value to check when a rule path matches nothing in :meth:`guard_view`.

        The default is ``None``: a rule on a value that does not exist is not
        checked. A package returns a :class:`GuardValue` when a missing value
        must count as a violation, e.g. a removed limit.
        """
        return None


def flatten(document: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Dotted paths of every leaf of a nested mapping; lists are leaves.

    Args:
        document: Nested mapping.
        prefix: Path of the mapping inside a larger one.

    Returns:
        ``(path, value)`` pairs in document order.
    """
    out: list[tuple[str, Any]] = []
    for key, value in document.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out += flatten(value, prefix=f"{path}.")
        else:
            out.append((path, value))
    return out


# ----------------------------------------------------------------------
# Parameter models derived from a function
# ----------------------------------------------------------------------
def argument_descriptions(doc: str | None) -> dict[str, str]:
    """Descriptions of the ``Args:`` section of a Google-style docstring.

    Args:
        doc: The docstring.

    Returns:
        ``{argument: description}``; multi-line descriptions are joined.
    """
    lines = inspect.cleandoc(doc or "").splitlines()
    out: dict[str, str] = {}
    inside, current, indent = False, None, None
    for line in lines:
        if not inside:
            inside = line.strip() == "Args:"
            continue
        if line and not line.startswith(" "):
            break  # next section, e.g. "Returns:"
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        match = re.match(r"\s*(\*{0,2}\w+)\s*(?:\([^)]*\))?:\s*(.*)", line)
        if match and (indent is None or depth <= indent):
            indent = depth
            current = match.group(1).lstrip("*")
            out[current] = match.group(2).strip()
        elif current is not None:
            out[current] = f"{out[current]} {line.strip()}".strip()
    return out


def parameter_model(
    function: Callable[..., Any],
    name: str,
    exclude: Iterable[str] = (),
    doc: str | None = None,
) -> type[BaseModel]:
    """Pydantic model of the keyword options of a function.

    Types and defaults come from the signature, descriptions from the
    ``Args:`` section of the docstring. A registered factory (cost function,
    optimizer, estimator) therefore needs no extra schema. Unknown options are
    rejected by the model.

    Args:
        function: The function or constructor.
        name: Name of the model.
        exclude: Arguments to leave out, e.g. run objects or ``self``.
        doc: Docstring of the model; the function's first line if ``None``.

    Returns:
        The model; ``model_json_schema()`` describes it.
    """
    try:
        hints = get_type_hints(function)
    except (NameError, TypeError):  # a forward reference that cannot be resolved
        hints = {}
    descriptions = argument_descriptions(function.__doc__)
    skip = set(exclude) | {"self", "cls"}
    fields: dict[str, Any] = {}
    for param in inspect.signature(function).parameters.values():
        if param.name in skip or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param.name] = (hints.get(param.name, Any), Field(default, description=descriptions.get(param.name)))
    model = create_model(name, __config__=STRICT, **fields)
    model.__doc__ = doc if doc is not None else (inspect.cleandoc(function.__doc__ or "").splitlines() or [""])[0]
    return model


__all__ = [
    "STRICT",
    "GuardValue",
    "SettingsModel",
    "SettingsValidationError",
    "argument_descriptions",
    "flatten",
    "parameter_model",
    "validation_messages",
]
