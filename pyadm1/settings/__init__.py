"""Settings that may be changed through an API, and the framework behind them.

Every PyADM1ODE package exposes its settings the same way:

- a root model derived from :class:`SettingsModel` (here :class:`PlantSettings`)
  that validates, converts to and from JSON and describes itself,
- ``read_settings(target)`` and ``apply_settings(target, settings)`` to
  move values between the settings and the running object,
- :class:`SettingsService` on a :class:`SettingsStore` for versions with
  author and reason, merge-patch changes, rollback and guard limits,
- :class:`SettingsBound` to keep a running object on the newest version.

The framework classes live here and are reused by the calibration, estimation
and control packages, so a service above them (REST, MCP) talks to one API.
"""

from .base import (
    STRICT,
    GuardValue,
    SettingsModel,
    SettingsValidationError,
    argument_descriptions,
    flatten,
    parameter_model,
    validation_messages,
)
from .guards import GuardRule, Guards, GuardViolation, flatten_rules, path_matches
from .patch import SettingsChange, merge_patch, settings_diff
from .plant import ChpSettings, DigesterSettings, PlantSettings, SolverSettings, apply_settings, read_settings
from .service import SettingsBound, SettingsService
from .store import (
    InMemorySettingsStore,
    JsonlSettingsStore,
    SettingsConflictError,
    SettingsStore,
    SettingsVersion,
    check_successor,
    utc_now,
)

__all__ = [
    "STRICT",
    "ChpSettings",
    "DigesterSettings",
    "GuardRule",
    "GuardValue",
    "GuardViolation",
    "Guards",
    "InMemorySettingsStore",
    "JsonlSettingsStore",
    "PlantSettings",
    "SettingsBound",
    "SettingsChange",
    "SettingsConflictError",
    "SettingsModel",
    "SettingsService",
    "SettingsStore",
    "SettingsValidationError",
    "SettingsVersion",
    "SolverSettings",
    "apply_settings",
    "argument_descriptions",
    "check_successor",
    "flatten",
    "flatten_rules",
    "merge_patch",
    "parameter_model",
    "path_matches",
    "read_settings",
    "settings_diff",
    "utc_now",
    "validation_messages",
]
