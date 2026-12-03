"""Read, check, change and roll back settings; bind them to a running object.

:class:`SettingsService` is the one place where settings change. Every change

1. is a JSON merge patch on the current settings (see :mod:`.patch`),
2. is validated by the settings model and checked against the guard limits,
3. is stored as a new, complete version with author and reason.

The service is the same in every PyADM1ODE package; only the settings model,
the guards and the ``apply`` function differ. It has no dependency on a web
or MCP framework: a server above only calls these methods.

Example:
    >>> service = SettingsService(JsonlSettingsStore("settings/history.jsonl", PlantSettings))
    >>> service.apply({"digesters": {"F1": {"T_ad": 311.15}}}, author="tyn", reason="Cooler winter run")
    >>> bound = SettingsBound(plant, service, apply_settings)
    >>> bound.sync()          # puts the newest version into the plant
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Generic, TypeVar

from pydantic import ValidationError

from .base import SettingsModel, SettingsValidationError, validation_messages
from .guards import Guards
from .patch import SettingsChange, merge_patch, settings_diff
from .store import SettingsConflictError, SettingsStore, SettingsVersion

TSettings = TypeVar("TSettings", bound=SettingsModel)


class SettingsService(Generic[TSettings]):
    """Versioned, checked settings of one plant or one component.

    Args:
        store: Where the versions are kept; it names the settings model.
        initial: Settings stored as version 1 when the store is empty;
            ``None`` for the model's defaults. Ignored for a store that has versions.
        guards: Guard rules; ``None`` checks nothing.
        author: Author of the initial version.

    Raises:
        SettingsValidationError: If the initial settings break a guard.
    """

    def __init__(
        self,
        store: SettingsStore[TSettings],
        initial: TSettings | None = None,
        guards: Guards | None = None,
        author: str = "system",
    ) -> None:
        self.store = store
        self.model: type[TSettings] = store.model
        self.guards = guards if guards is not None else Guards.none()
        if store.latest() is None:
            settings = initial if initial is not None else self.model()
            self._check_guards(settings)
            store.append(
                SettingsVersion[self.model](  # type: ignore[valid-type]
                    version=1, parent=None, author=author, reason="Initial settings", kind="initial", settings=settings
                )
            )

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    def current(self) -> SettingsVersion[TSettings]:
        """The newest version."""
        latest = self.store.latest()
        if latest is None:  # pragma: no cover - the constructor always stores version 1
            raise RuntimeError("The settings store is empty.")
        return latest

    @property
    def settings(self) -> TSettings:
        """The newest settings."""
        return self.current().settings

    def history(self) -> list[SettingsVersion[TSettings]]:
        """All versions, oldest first."""
        return self.store.versions()

    def get(self, version: int) -> SettingsVersion[TSettings]:
        """One version by number.

        Raises:
            KeyError: If there is no such version.
        """
        for item in self.store.versions():
            if item.version == version:
                return item
        raise KeyError(f"No settings version {version}.")

    def diff(self, old: int, new: int | None = None) -> list[SettingsChange]:
        """Changed values between two versions.

        Args:
            old: Earlier version.
            new: Later version; ``None`` for the newest.

        Returns:
            The changes.
        """
        later = self.current() if new is None else self.get(new)
        return settings_diff(self.get(old).settings.to_document(), later.settings.to_document())

    def describe(self) -> dict[str, Any]:
        """JSON schema of the settings model, see :meth:`SettingsModel.describe`."""
        return self.model.describe()

    # ------------------------------------------------------------------
    # Checking
    # ------------------------------------------------------------------
    def validate(self, patch: Mapping[str, Any]) -> TSettings:
        """Settings after a change, checked but not stored.

        Args:
            patch: JSON merge patch on the current settings.

        Returns:
            The new settings.

        Raises:
            SettingsValidationError: If the result is invalid or breaks a guard.
        """
        document = self.model.prepare_patch(self.settings.to_document(), patch)
        try:
            settings = self.model.model_validate(merge_patch(document, patch))
        except ValidationError as exc:
            raise SettingsValidationError(validation_messages(exc)) from None
        self._check_guards(settings)
        return settings

    def changes(self, patch: Mapping[str, Any]) -> list[SettingsChange]:
        """Values a change would alter, checked like :meth:`validate`."""
        return settings_diff(self.settings.to_document(), self.validate(patch).to_document())

    def _check_guards(self, settings: TSettings) -> None:
        """Raise ``SettingsValidationError`` when ``settings`` violate a guard."""
        violations = self.guards.check(settings)
        if violations:
            raise SettingsValidationError([str(v) for v in violations], violations)

    # ------------------------------------------------------------------
    # Changing
    # ------------------------------------------------------------------
    def apply(
        self, patch: Mapping[str, Any], *, author: str, reason: str, expected_version: int | None = None
    ) -> SettingsVersion[TSettings]:
        """Check a change and store it as a new version.

        Args:
            patch: JSON merge patch on the current settings.
            author: Who makes the change.
            reason: Why.
            expected_version: The version the change was made against. If it
                is no longer the newest, nothing is stored, so two clients
                cannot overwrite each other's change unnoticed.

        Returns:
            The new version, or the current one if nothing changes.

        Raises:
            SettingsValidationError: If the change is invalid or breaks a guard.
            SettingsConflictError: If ``expected_version`` is not the newest.
        """
        current = self._expect(expected_version)
        settings = self.validate(patch)
        if not settings_diff(current.settings.to_document(), settings.to_document()):
            return current
        return self._store(current, settings, author=author, reason=reason, kind="change")

    def replace(
        self, settings: TSettings, *, author: str, reason: str, expected_version: int | None = None
    ) -> SettingsVersion[TSettings]:
        """Store complete settings as a new version, e.g. values read from a plant.

        Args:
            settings: The complete settings.
            author: Who makes the change.
            reason: Why.
            expected_version: See :meth:`apply`.

        Returns:
            The new version, or the current one if nothing changes.

        Raises:
            SettingsValidationError: If the settings break a guard.
            SettingsConflictError: If ``expected_version`` is not the newest.
        """
        current = self._expect(expected_version)
        self._check_guards(settings)
        if not settings_diff(current.settings.to_document(), settings.to_document()):
            return current
        return self._store(current, settings, author=author, reason=reason, kind="change")

    def rollback(
        self, version: int, *, author: str, reason: str, expected_version: int | None = None
    ) -> SettingsVersion[TSettings]:
        """Restore the content of an earlier version as a new version.

        The restored settings are checked against today's guards.

        Args:
            version: The version to restore.
            author: Who rolls back.
            reason: Why.
            expected_version: See :meth:`apply`.

        Returns:
            The new version.

        Raises:
            KeyError: If there is no such version.
            SettingsValidationError: If the old settings break a current guard.
            SettingsConflictError: If ``expected_version`` is not the newest.
        """
        current = self._expect(expected_version)
        source = self.get(version)
        self._check_guards(source.settings)
        return self._store(current, source.settings, author=author, reason=reason, kind="rollback", source_version=version)

    def _expect(self, expected_version: int | None) -> SettingsVersion[TSettings]:
        """Return the current version, or raise when it differs from ``expected_version``."""
        current = self.current()
        if expected_version is not None and expected_version != current.version:
            raise SettingsConflictError(
                f"The settings are at version {current.version}, the change was made against {expected_version}."
            )
        return current

    def _store(self, current: SettingsVersion[TSettings], settings: TSettings, **fields: Any) -> SettingsVersion[TSettings]:
        """Append ``settings`` as the successor of ``current`` and return the new version."""
        version = SettingsVersion[self.model](  # type: ignore[valid-type]
            version=current.version + 1, parent=current.version, settings=settings, **fields
        )
        self.store.append(version)
        return version


class SettingsBound(Generic[TSettings]):
    """A running object that follows the newest settings of a service.

    :meth:`sync` applies the newest version if it is not applied yet. A
    package wraps the object's main call (``solve``, ``step``, ``calibrate``)
    so that it syncs first; everything else is passed to the wrapped object.

    Args:
        target: The object the settings are applied to.
        service: Source of the settings.
        apply: ``apply(target, settings, runtime)``; the package's ``apply_settings``.
        runtime: Run objects the apply function needs, e.g. ``{"tariff": ...}``.

    Attributes:
        applied_version: Version used by the latest sync; ``None`` before the first.
        versions_used: Version used by each wrapped call, in order.
    """

    def __init__(
        self,
        target: Any,
        service: SettingsService[TSettings],
        apply: Callable[[Any, TSettings, Mapping[str, Any]], None],
        runtime: Mapping[str, Any] | None = None,
    ) -> None:
        self.target = target
        self.service = service
        self.apply = apply
        self.runtime = dict(runtime or {})
        self.applied_version: int | None = None
        self.versions_used: list[int] = []

    def sync(self) -> int:
        """Apply the newest version if it is not applied yet.

        Returns:
            The applied version.
        """
        current = self.service.current()
        if current.version != self.applied_version:
            self.apply(self.target, current.settings, self.runtime)
            self.applied_version = current.version
        return current.version

    def __getattr__(self, name: str) -> Any:
        """Delegate every other attribute to the bound target."""
        return getattr(self.target, name)


__all__ = ["SettingsBound", "SettingsService"]
