# pyadm1/components/feeding/substrate_storage.py
"""
Substrate Storage Component

Models storage facilities for different substrate types including silos for
solid substrates and tanks for liquid substrates. Tracks inventory, the
quality of the stored substrate over time, and capacity utilization.

Storage Types:
- Silos (horizontal, vertical, bunker) for solid substrates
- Tanks (above-ground, below-ground) for liquid substrates
- Open storage (clamps, piles) for seasonal substrates

Quality over time
-----------------
A storage holds batches: what was stored, how long it has been there and its
quality. The quality of a batch is the share of its degradable organic matter
that is still there, relative to the analysis of the substrate; 1 is the
analysed substrate. It falls with a first-order rate,

    ``quality(age) = quality_at_delivery * exp(-degradation_rate * age)``,

and the lost organic matter leaves the storage as gas, so the stock shrinks by
that mass. A feeder draws the oldest batch first, and the plant hands the
quality of what was drawn to the digester, which lowers the degradable pools
of that substrate accordingly (see
:meth:`pyadm1.substrates.Feedstock.blended_concentrations`).

What the operator knows goes into the batches: how much has been stored for
how long (``batches=[{"amount": 800, "age_days": 120}]``), optionally the
quality at delivery and a measured loss rate. Without any information the
storage is unlimited and every tonne has the analysed quality.

Loss rates
----------
The default rates per storage type are estimates, not fitted values. For
orientation: Köhler et al. (2013) measured dry matter losses of 9 to 12 % on
average in 48 farm bunker silos and suggest 8 % as a guideline for good
practice; Borreani et al. (2018) review the causes. Their figure is what a
whole silo loses between filling and feed-out, the mean over silage of every
storage time. On that basis a silo that is emptied evenly loses, with the
bunker default of 0.001 1/d at 15 °C, 8 % of its dry matter when it is emptied
over 180 days, 12 % over 270 days and 15 % over a year. The default thus
matches the measured range for a feed-out over seven to nine months and is
above it for a full year. A single batch loses more than the silo mean: 8 %
after 90 days, 16 % after 180. Measured losses also contain the fermentation
loss of the first weeks, which a first-order rate spreads over the whole
time. Give ``degradation_rate`` when the losses of a silo are known.

References:
- Köhler, B., Diepolder, M., Ostertag, J., Thurner, S., Spiekers, H. (2013):
  Dry matter losses of grass, lucerne and maize silages in bunker silos.
  Agricultural and Food Science 22, 145-150.
- Borreani, G., Tabacco, E., Schmidt, R.J., Holmes, B.J., Muck, R.E. (2018):
  Silage review: Factors affecting dry matter and quality losses in silages.
  Journal of Dairy Science 101, 3952-3979.

Example:
    >>> from pyadm1.components.feeding import SubstrateStorage
    >>>
    >>> # Maize silage that has been in the bunker for four months
    >>> silo = SubstrateStorage(
    ...     component_id="silo1",
    ...     storage_type="bunker_silo",
    ...     substrate_type="corn_silage",
    ...     capacity=1000,
    ...     batches=[{"amount": 800, "age_days": 120}],
    ... )
    >>> result = silo.step(t=0, dt=1, inputs={'withdrawal_rate': 15})
    >>> print(f"Level: {result['current_level']:.1f} t, quality {result['quality_withdrawn']:.2f}")
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from ..base import Component, ComponentType


class StorageType(str, Enum):
    """Enumeration of storage types."""

    VERTICAL_SILO = "vertical_silo"
    HORIZONTAL_SILO = "horizontal_silo"
    BUNKER_SILO = "bunker_silo"
    ABOVE_GROUND_TANK = "above_ground_tank"
    BELOW_GROUND_TANK = "below_ground_tank"
    CLAMP = "clamp"
    PILE = "pile"


class SubstrateType(str, Enum):
    """Enumeration of substrate categories."""

    CORN_SILAGE = "corn_silage"
    GRASS_SILAGE = "grass_silage"
    WHOLE_CROP_SILAGE = "whole_crop_silage"
    MANURE_LIQUID = "manure_liquid"
    MANURE_SOLID = "manure_solid"
    BIOWASTE = "biowaste"
    FOOD_WASTE = "food_waste"
    GENERIC_SOLID = "generic_solid"
    GENERIC_LIQUID = "generic_liquid"


class WithdrawalOrder(str, Enum):
    """Which batches a withdrawal takes."""

    #: Oldest batch first, as a silo that is emptied in the order it was filled.
    FIFO = "fifo"
    #: From all batches in proportion, as a stirred tank.
    MIXED = "mixed"


@dataclass
class StorageBatch:
    """One delivery in a storage.

    Attributes:
        amount: Fresh matter still in the storage [t or m³].
        age: Time the batch has been stored [d].
        quality: Share of its degradable organic matter that is still there,
            relative to the analysis of the substrate [-].
        label: Free text, e.g. the harvest or the delivery note.
    """

    amount: float
    age: float = 0.0
    quality: float = 1.0
    label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The batch as a JSON-compatible mapping."""
        return {"amount": float(self.amount), "age": float(self.age), "quality": float(self.quality), "label": self.label}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StorageBatch:
        """Build a batch from a mapping; ``age_days`` is accepted for ``age``.

        Raises:
            ValueError: If the amount, age or quality is negative.
        """
        amount = float(data.get("amount", 0.0))
        age = float(data.get("age", data.get("age_days", 0.0)))
        quality = float(data.get("quality", 1.0))
        if amount < 0.0 or age < 0.0 or quality < 0.0:
            raise ValueError(f"A batch needs a non-negative amount, age and quality, got {dict(data)}")
        return cls(amount=amount, age=age, quality=quality, label=data.get("label"))


class SubstrateStorage(Component):
    """
    Storage facility component for biogas plant substrates.

    Models storage of different substrate types with inventory tracking,
    the quality of every stored batch over time, and capacity management.
    Supports both solid (silage, solid manure) and liquid (liquid manure,
    slurry) substrates.

    Attributes:
        storage_type: Type of storage facility
        substrate_type: Category of substrate stored
        capacity: Maximum storage capacity [t or m³]
        current_level: Current inventory level [t or m³]
        quality_factor: Mean quality of the stock relative to the analysed
            substrate (0-1), weighted by mass
        degradation_rate: Loss rate of the degradable organic matter [1/d]
        batches: The stored batches, oldest first
        withdrawal_quality: Quality of what the last withdrawal took
        quality_history: Recorded level and quality over time
        density: Substrate bulk density [kg/m³]
        dry_matter: Dry matter content [%]
        vs_content: Volatile solids [% of DM]

    Example:
        >>> storage = SubstrateStorage(
        ...     "silo1",
        ...     storage_type="vertical_silo",
        ...     substrate_type="corn_silage",
        ...     capacity=1000,
        ...     initial_level=600
        ... )
        >>> storage.initialize()
        >>> outputs = storage.step(0, 1, {'withdrawal_rate': 15})
    """

    # Defaults for storages unpickled from a release without these attributes.
    withdrawal_order = WithdrawalOrder.FIFO
    withdrawal_quality = 1.0
    history_interval = 1.0
    # Level and quality an unlimited storage reports when a state was given.
    _reported_level: float | None = None
    _reported_quality: float | None = None

    def __init__(
        self,
        component_id: str,
        storage_type: str = "vertical_silo",
        substrate_type: str = "corn_silage",
        capacity: float = 1000.0,
        initial_level: float | None = None,
        degradation_rate: float | None = None,
        temperature: float = 288.15,  # 15°C
        name: str | None = None,
        density: float | None = None,
        dry_matter: float | None = None,
        vs_content: float | None = None,
        batches: Sequence[Mapping[str, Any] | StorageBatch] | None = None,
        withdrawal: str = "fifo",
        history_interval: float = 1.0,
    ):
        """
        Initialize substrate storage component.

        Args:
            component_id: Unique identifier
            storage_type: Type of storage ("vertical_silo", "tank", etc.)
            substrate_type: Substrate category ("corn_silage", "manure_liquid", etc.)
            capacity: Maximum capacity [t or m³]
            initial_level: Initial inventory [t or m³]. ``None`` (default)
                makes the stock unlimited: the storage always delivers what is
                asked, tracks no level, needs no refills and loses nothing to
                degradation. Use it when the operator gave no information on
                the stock; every tonne then has the analysed quality. Pass a
                number (``0.0`` for an empty storage) to track the stock; it
                counts as stored at the start of the simulation.
            degradation_rate: Loss rate of the degradable organic matter
                [1/d] (estimated from the storage type and temperature if
                None; 0 for a loss-free storage)
            temperature: Storage temperature [K]
            name: Human-readable name
            density: Bulk density [kg/m³]; a typical value if None
            dry_matter: Dry matter [% FM]; a typical value if None
            vs_content: Volatile solids [% of DM]; a typical value if None
            batches: What is in the storage at the start, oldest first: one
                mapping per batch with ``amount`` [t or m³] (what is there
                now), ``age_days`` (how long it has been stored, default 0),
                ``quality`` (at delivery, default 1 = as analysed) and an
                optional ``label``. The quality at the start follows from the
                age and the loss rate. Given batches replace
                ``initial_level``.
            withdrawal: ``"fifo"`` draws the oldest batch first, ``"mixed"``
                from all batches in proportion.
            history_interval: Shortest time between two entries of
                ``quality_history`` [d].

        Raises:
            ValueError: If the batches hold more than the capacity.
        """
        super().__init__(component_id, ComponentType.SUBSTRATE_STORAGE, name)

        # Configuration
        self.storage_type = StorageType(storage_type.lower())
        self.substrate_type = SubstrateType(substrate_type.lower())
        self.capacity = float(capacity)
        self.temperature = float(temperature)
        self.withdrawal_order = WithdrawalOrder(str(withdrawal).lower())
        self.history_interval = float(history_interval)

        # Substrate properties: typical values per substrate type, replaced
        # by the measured ones where given (e.g. from the Feedstock).
        self._set_substrate_properties()
        if density is not None:
            self.density = float(density)
        if dry_matter is not None:
            self.dry_matter = float(dry_matter)
        if vs_content is not None:
            self.vs_content = float(vs_content)

        # Degradation parameters. A rate given by the user is kept; only an
        # estimated one follows the storage temperature.
        self._degradation_rate_given = degradation_rate is not None
        # An explicit 0.0 means loss-free storage and must not fall back to the estimate.
        self.degradation_rate = self._estimate_degradation_rate() if degradation_rate is None else float(degradation_rate)

        # Inventory. An unlimited storage reports itself as full and is
        # never drawn down; only the cumulative withdrawals are counted.
        self.unlimited = initial_level is None and batches is None
        self._batches: list[StorageBatch] = []
        if batches is not None:
            for item in batches:
                batch = item if isinstance(item, StorageBatch) else StorageBatch.from_dict(item)
                # The operator states the quality at delivery; the storage
                # time since then has already taken its share.
                aged = batch.quality * float(np.exp(-self.degradation_rate * batch.age))
                self._batches.append(StorageBatch(batch.amount, batch.age, aged, batch.label))
            self._batches.sort(key=lambda b: -b.age)
            if self.current_level > self.capacity * (1.0 + 1.0e-9):
                raise ValueError(
                    f"Storage '{component_id}': the batches hold {self.current_level:g}, "
                    f"more than the capacity of {self.capacity:g}."
                )
        elif initial_level is not None and float(initial_level) > 0.0:
            self._batches.append(StorageBatch(float(min(initial_level, capacity))))

        # Storage losses
        self.cumulative_losses = 0.0  # Total mass lost [t or m³]
        self.cumulative_withdrawals = 0.0  # Total withdrawn [t or m³]

        # Tracking
        self.storage_time = 0.0  # Time since the last refill [days]
        self.n_refills = 0
        self.withdrawal_quality = self._next_quality()
        self.quality_history: list[dict[str, float]] = []
        self._history_entry: dict[str, float] | None = None

        # Initialize
        self.initialize()

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled storage; one from before the batches gets a single batch."""
        state = dict(state)
        level = state.pop("current_level", None)
        quality = state.pop("quality_factor", None)
        self.__dict__.update(state)
        if "_batches" not in state:
            self._batches = []
            if not state.get("unlimited", False) and level:
                self._batches.append(StorageBatch(float(level), float(state.get("storage_time", 0.0)), float(quality or 1.0)))
            self.quality_history = []
            self._history_entry = None
            self.withdrawal_quality = self._next_quality()

    # ------------------------------------------------------------------
    # Stock
    # ------------------------------------------------------------------
    @property
    def batches(self) -> list[StorageBatch]:
        """The stored batches, oldest first (copies)."""
        return [StorageBatch(b.amount, b.age, b.quality, b.label) for b in self._batches]

    @property
    def current_level(self) -> float:
        """Inventory [t or m³]; the capacity for an unlimited storage."""
        if self.unlimited:
            return float(self.capacity if self._reported_level is None else self._reported_level)
        return float(sum(b.amount for b in self._batches))

    @property
    def quality_factor(self) -> float:
        """Mean quality of the stock, weighted by mass; 1 for an empty or unlimited storage."""
        if self.unlimited:
            return 1.0 if self._reported_quality is None else float(self._reported_quality)
        level = sum(b.amount for b in self._batches)
        if level <= 0.0:
            return 1.0
        return float(sum(b.amount * b.quality for b in self._batches) / level)

    @property
    def organic_fraction(self) -> float:
        """Organic dry matter of the fresh matter [kg/kg], the matter a storage loss takes from."""
        return float(self.dry_matter) / 100.0 * float(self.vs_content) / 100.0

    @property
    def available_stock(self) -> float:
        """Stock a feeder may draw from [t or m³]; infinite for an unlimited storage."""
        return float("inf") if self.unlimited else float(self.current_level)

    def add_batch(self, amount: float, age_days: float = 0.0, quality: float = 1.0, label: str | None = None) -> float:
        """
        Store a delivery.

        Args:
            amount: Fresh matter delivered [t or m³].
            age_days: Time the delivery was stored elsewhere before [d]; its
                quality is lowered by the loss over that time.
            quality: Quality at delivery relative to the analysed substrate
                (1 = as analysed).
            label: Free text, e.g. the harvest.

        Returns:
            Amount actually stored, limited by the free capacity. An
            unlimited storage stores nothing and returns 0.

        Raises:
            ValueError: If the amount, age or quality is negative.
        """
        if amount < 0.0 or age_days < 0.0 or quality < 0.0:
            raise ValueError(f"A batch needs a non-negative amount, age and quality, got {amount}, {age_days}, {quality}")
        if self.unlimited:
            return 0.0
        added = min(float(amount), max(self.capacity - self.current_level, 0.0))
        if added > 0.0:
            aged = float(quality) * float(np.exp(-self.degradation_rate * float(age_days)))
            self._batches.append(StorageBatch(added, float(age_days), aged, label))
            self._batches.sort(key=lambda b: -b.age)
            self.storage_time = 0.0
            self.n_refills += 1
        return added

    def expected_quality(self, days: float) -> float:
        """
        Quality the stock will have after more storage time, without withdrawals.

        Args:
            days: Further storage time [d].

        Returns:
            Mean quality of the present batches after that time.
        """
        return self.quality_factor * float(np.exp(-self.degradation_rate * max(float(days), 0.0)))

    # ------------------------------------------------------------------
    # Component interface
    # ------------------------------------------------------------------
    def initialize(self, initial_state: dict[str, Any] | None = None) -> None:
        """
        Initialize storage state.

        Args:
            initial_state: Optional initial state with keys:
                - 'batches': The stored batches (mappings as written by ``to_dict``)
                - 'current_level': Inventory level [t or m³]; with
                  'quality_factor' and 'storage_time' it stands for one batch
                  when no 'batches' are given
                - 'quality_factor': Quality factor (0-1)
                - 'storage_time': Time since the last refill [days]
                - 'cumulative_losses': Total losses [t or m³]
                - 'quality_history': Recorded level and quality over time
        """
        if initial_state:
            self.storage_time = float(initial_state.get("storage_time", 0.0))
            self.cumulative_losses = float(initial_state.get("cumulative_losses", 0.0))
            self._restore_stock(initial_state)
            if initial_state.get("quality_history") is not None:
                self.quality_history = [dict(entry) for entry in initial_state["quality_history"]]
            self.withdrawal_quality = float(initial_state.get("withdrawal_quality", self._next_quality()))

        self.state = self._state()

        self.outputs_data = {
            "current_level": self.current_level,
            "utilization": self.current_level / max(1e-6, self.capacity),
            "quality_factor": self.quality_factor,
            "quality_withdrawn": self.withdrawal_quality,
            "available_mass": self.current_level * self.quality_factor,
            "degradation_rate": self.degradation_rate,
            "is_empty": self.current_level < 1e-3,
            "is_full": self.current_level > 0.95 * self.capacity,
        }

        self._initialized = True

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot taken with :meth:`get_state`, its batches included."""
        super().set_state(state)
        self._restore_stock(self.state)
        self.state.update(self._state())

    def _restore_stock(self, state: Mapping[str, Any]) -> None:
        """
        Set the stock from a state.

        The batches are restored when the state has them; a state from before
        the batches stands for one batch. A level or quality that differs
        from the batches was edited by hand and wins: the batches are scaled
        to it.

        Args:
            state: A state as written by ``to_dict`` or ``get_state``.
        """
        level = state.get("current_level")
        quality = state.get("quality_factor")
        if self.unlimited:
            # Nothing is tracked; the given level and quality are only reported.
            if level is not None:
                self._reported_level = min(float(level), self.capacity)
            if quality is not None:
                self._reported_quality = float(quality)
            return
        if state.get("batches") is not None:
            self._batches = [StorageBatch.from_dict(item) for item in state["batches"]]
        elif level is not None or quality is not None:
            amount = min(float(self.current_level if level is None else level), self.capacity)
            self._batches = [StorageBatch(amount, self.storage_time, 1.0)] if amount > 0.0 else []
        if not self._batches:
            return
        if level is not None:
            target = min(float(level), self.capacity)
            present = sum(b.amount for b in self._batches)
            if present > 0.0 and abs(target - present) > 1.0e-9 * max(present, 1.0):
                for batch in self._batches:
                    batch.amount *= target / present
                self._batches = [b for b in self._batches if b.amount > 1.0e-12]
        if quality is not None and self._batches:
            present = self.quality_factor
            if present > 0.0 and abs(float(quality) - present) > 1.0e-9:
                for batch in self._batches:
                    batch.quality *= float(quality) / present

    def step(self, t: float, dt: float, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Perform one simulation time step.

        Args:
            t: Current time [days]
            dt: Time step [days]
            inputs: Input data with optional keys:
                - 'withdrawal_rate': Withdrawal rate [t/d or m³/d]
                - 'refill_amount': Amount to add [t or m³]
                - 'refill_quality': Quality of refill (0-1)
                - 'refill_age': Time the refill was stored before [days]
                - 'temperature': Ambient/storage temperature [K]

        Returns:
            Dict with keys:
                - 'current_level': Current inventory [t or m³]
                - 'utilization': Fill level (0-1)
                - 'quality_factor': Mean quality of the stock (0-1)
                - 'quality_withdrawn': Quality of what was withdrawn in this
                  step; of the batch that is next when nothing was withdrawn
                - 'available_mass': Usable inventory [t or m³]
                - 'degradation_rate': Current degradation rate [1/d]
                - 'losses_this_step': Mass lost this timestep [t or m³]
                - 'withdrawn_this_step': Mass withdrawn [t or m³]
                - 'oldest_batch_age': Age of the oldest batch [days]
                - 'n_batches': Number of batches
                - 'is_empty': Storage empty flag
                - 'is_full': Storage full flag
        """
        # Update temperature if provided
        if "temperature" in inputs:
            self.temperature = float(inputs["temperature"])
            if not self._degradation_rate_given:
                self.degradation_rate = self._estimate_degradation_rate()

        # Handle refilling
        refill_amount = float(inputs.get("refill_amount", 0.0))
        if refill_amount > 0 and not self.unlimited:
            self._add_substrate(refill_amount, float(inputs.get("refill_quality", 1.0)), float(inputs.get("refill_age", 0.0)))

        # Calculate quality degradation (an unlimited stock is always fresh)
        losses_this_step = 0.0 if self.unlimited else self._calculate_degradation_losses(dt)

        # Handle withdrawal
        withdrawal_rate = float(inputs.get("withdrawal_rate", 0.0))
        self.withdrawal_quality = self._next_quality()
        withdrawn_this_step = self._withdraw_substrate(withdrawal_rate, dt)

        # Update storage time
        self.storage_time += dt

        self._record_history(t + dt, withdrawn_this_step)

        # Update state
        self.state.update(self._state())

        # Prepare outputs
        self.outputs_data = {
            "current_level": float(self.current_level),
            "utilization": float(self.current_level / max(1e-6, self.capacity)),
            "quality_factor": float(self.quality_factor),
            "quality_withdrawn": float(self.withdrawal_quality),
            "available_mass": float(self.current_level * self.quality_factor),
            "degradation_rate": float(self.degradation_rate),
            "losses_this_step": float(losses_this_step),
            "withdrawn_this_step": float(withdrawn_this_step),
            "is_empty": bool(self.current_level < 1e-3),
            "is_full": bool(self.current_level > 0.95 * self.capacity),
            "storage_time": float(self.storage_time),
            "oldest_batch_age": float(self._batches[0].age) if self._batches else 0.0,
            "n_batches": len(self._batches),
            "dry_matter": float(self.dry_matter),
            "vs_content": float(self.vs_content),
            "unlimited": bool(self.unlimited),
        }

        return self.outputs_data

    def withdraw(self, amount: float) -> float:
        """
        Take substrate out of the storage between steps.

        A feeder decides how much it draws only after it has seen the stock, so
        the plant steps the storage first (losses, refill) and books the
        feeder's actual withdrawal here, without running the step twice.
        ``withdrawal_quality`` then holds the quality of what was taken.

        Args:
            amount: Requested amount [same unit as ``capacity``, tonnes FM in a plant].

        Returns:
            Amount actually withdrawn, limited by the stock.
        """
        actual = self._withdraw_substrate(max(0.0, float(amount)), 1.0)

        if self._history_entry is not None and actual > 0.0:
            before = self._history_entry["withdrawn"]
            self._history_entry["quality_withdrawn"] = (
                self._history_entry["quality_withdrawn"] * before + self.withdrawal_quality * actual
            ) / (before + actual)
            self._history_entry["withdrawn"] = before + actual
            self._history_entry["level"] = float(self.current_level)
            self._history_entry["quality"] = float(self.quality_factor)

        self.state.update(self._state())
        self.outputs_data.update(
            {
                "current_level": float(self.current_level),
                "utilization": float(self.current_level / max(1e-6, self.capacity)),
                "quality_factor": float(self.quality_factor),
                "quality_withdrawn": float(self.withdrawal_quality),
                "available_mass": float(self.current_level * self.quality_factor),
                "withdrawn_this_step": float(self.outputs_data.get("withdrawn_this_step", 0.0) + actual),
                "is_empty": bool(self.current_level < 1e-3),
                "is_full": bool(self.current_level > 0.95 * self.capacity),
            }
        )
        return actual

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _state(self) -> dict[str, Any]:
        """The state as stored in ``to_dict``."""
        return {
            "current_level": self.current_level,
            "quality_factor": self.quality_factor,
            "storage_time": self.storage_time,
            "cumulative_losses": self.cumulative_losses,
            "cumulative_withdrawals": self.cumulative_withdrawals,
            "n_refills": self.n_refills,
            "withdrawal_quality": self.withdrawal_quality,
            "batches": [b.to_dict() for b in self._batches],
            # The list itself, not a copy: it is long and written every step.
            "quality_history": self.quality_history,
        }

    def _next_quality(self) -> float:
        """Quality of what the next withdrawal takes first."""
        if self.unlimited or not self._batches:
            return 1.0
        if self.withdrawal_order == WithdrawalOrder.MIXED:
            return self.quality_factor
        return float(self._batches[0].quality)

    def _record_history(self, time: float, withdrawn: float) -> None:
        """Append level and quality to the history, at most once per ``history_interval``."""
        self._history_entry = None
        if self.unlimited:
            return
        if self.quality_history and time - self.quality_history[-1]["t"] < self.history_interval - 1.0e-9:
            return
        self._history_entry = {
            "t": float(time),
            "level": float(self.current_level),
            "quality": float(self.quality_factor),
            "withdrawn": float(withdrawn),
            "quality_withdrawn": float(self.withdrawal_quality),
        }
        self.quality_history.append(self._history_entry)

    def _add_substrate(self, amount: float, quality: float = 1.0, age_days: float = 0.0) -> None:
        """
        Add substrate to storage as a new batch.

        Args:
            amount: Amount to add [t or m³]
            quality: Quality of added substrate (0-1)
            age_days: Time it was stored before [days]
        """
        self.add_batch(amount, age_days=age_days, quality=min(1.0, quality))

    def _withdraw_substrate(self, rate: float, dt: float) -> float:
        """
        Withdraw substrate from storage.

        Args:
            rate: Withdrawal rate [t/d or m³/d]
            dt: Time step [days]

        Returns:
            Actual amount withdrawn [t or m³]
        """
        requested = rate * dt
        if self.unlimited:
            self.cumulative_withdrawals += requested
            self.withdrawal_quality = 1.0
            return requested

        actual = min(requested, self.current_level)
        if actual <= 0.0:
            return 0.0

        taken_quality = 0.0
        if self.withdrawal_order == WithdrawalOrder.MIXED:
            share = actual / self.current_level
            for batch in self._batches:
                taken_quality += batch.amount * share * batch.quality
                batch.amount *= 1.0 - share
        else:
            remaining = actual
            for batch in self._batches:
                taken = min(batch.amount, remaining)
                taken_quality += taken * batch.quality
                batch.amount -= taken
                remaining -= taken
                if remaining <= 0.0:
                    break
        self._batches = [b for b in self._batches if b.amount > 1.0e-12]
        self.withdrawal_quality = taken_quality / actual
        self.cumulative_withdrawals += actual

        return actual

    def _calculate_degradation_losses(self, dt: float) -> float:
        """
        Age every batch by one step.

        The degradable organic matter of a batch falls with the first-order
        rate; what is lost leaves as gas. Water, ash and inert matter stay,
        so a batch loses its organic share times the quality it lost.

        Args:
            dt: Time step [days]

        Returns:
            Mass lost [t or m³]
        """
        decay = float(np.exp(-self.degradation_rate * dt))
        organic = self.organic_fraction
        mass_loss = 0.0
        for batch in self._batches:
            batch.age += dt
            if batch.amount < 1e-6:
                continue
            new_quality = max(0.0, batch.quality * decay)
            # Mass the batch had with the analysed quality, from its present
            # mass and the organic matter it has lost since.
            reference = batch.amount / max(1.0 - organic * (1.0 - min(batch.quality, 1.0)), 1.0e-9)
            lost = min(reference * organic * (batch.quality - new_quality), batch.amount)
            batch.quality = new_quality
            batch.amount -= lost
            mass_loss += lost

        self.cumulative_losses += mass_loss
        return mass_loss

    def _estimate_degradation_rate(self) -> float:
        """
        Estimate degradation rate based on storage type and conditions.

        The base rates are estimates without a fitted source, see the module
        docstring for how they compare with measured silo losses.

        Returns:
            Degradation rate [1/d]
        """
        # Base rates for different storage types [1/d]
        base_rates = {
            StorageType.VERTICAL_SILO: 0.0005,  # well sealed, very low losses
            StorageType.HORIZONTAL_SILO: 0.0008,  # good sealing
            StorageType.BUNKER_SILO: 0.001,  # moderate losses
            StorageType.CLAMP: 0.0025,  # higher losses
            StorageType.PILE: 0.004,  # highest losses
            StorageType.ABOVE_GROUND_TANK: 0.0002,  # very low for liquids
            StorageType.BELOW_GROUND_TANK: 0.0001,  # lowest losses
        }

        base_rate = base_rates.get(self.storage_type, 0.001)

        # Temperature correction (Q10 = 2)
        T_ref = 288.15  # 15°C reference
        T_factor = 2.0 ** ((self.temperature - T_ref) / 10.0)

        # Storage type modifier
        if self.storage_type in [
            StorageType.ABOVE_GROUND_TANK,
            StorageType.BELOW_GROUND_TANK,
        ]:
            # Liquid storage has minimal degradation if sealed
            # Further limit temperature effect for liquid storage
            T_factor = min(T_factor, 1.2)  # Changed from 1.5

        return base_rate * T_factor

    def _set_substrate_properties(self) -> None:
        """Set typical substrate properties based on substrate type."""
        # Default properties (density, DM, VS)
        properties = {
            SubstrateType.CORN_SILAGE: (650, 35, 95),
            SubstrateType.GRASS_SILAGE: (700, 30, 92),
            SubstrateType.WHOLE_CROP_SILAGE: (680, 32, 94),
            SubstrateType.MANURE_LIQUID: (1020, 8, 80),
            SubstrateType.MANURE_SOLID: (850, 25, 75),
            SubstrateType.BIOWASTE: (900, 35, 85),
            SubstrateType.FOOD_WASTE: (1000, 20, 90),
            SubstrateType.GENERIC_SOLID: (700, 30, 90),
            SubstrateType.GENERIC_LIQUID: (1000, 10, 80),
        }

        self.density, self.dry_matter, self.vs_content = properties.get(self.substrate_type, (800, 25, 85))

    def to_dict(self) -> dict[str, Any]:
        """Serialize storage to dictionary."""
        return {
            "component_id": self.component_id,
            "component_type": self.component_type.value,
            "name": self.name,
            "storage_type": self.storage_type.value,
            "substrate_type": self.substrate_type.value,
            "capacity": self.capacity,
            "unlimited": self.unlimited,
            "temperature": self.temperature,
            # An estimated rate is stored as None so it keeps following the
            # storage temperature after a reload.
            "degradation_rate": self.degradation_rate if self._degradation_rate_given else None,
            "density": self.density,
            "dry_matter": self.dry_matter,
            "vs_content": self.vs_content,
            "withdrawal": self.withdrawal_order.value,
            "history_interval": self.history_interval,
            "state": {**self._state(), "quality_history": [dict(entry) for entry in self.quality_history]},
            "inputs": self.inputs,
            "outputs": self.outputs,
        }

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> SubstrateStorage:
        """Create storage from dictionary."""
        storage = cls(
            component_id=config["component_id"],
            storage_type=config.get("storage_type", "vertical_silo"),
            substrate_type=config.get("substrate_type", "corn_silage"),
            capacity=config.get("capacity", 1000.0),
            # Files written before the flag existed always tracked their stock.
            initial_level=None if config.get("unlimited", False) else 0.0,
            degradation_rate=config.get("degradation_rate"),
            temperature=config.get("temperature", 288.15),
            name=config.get("name"),
            density=config.get("density"),
            dry_matter=config.get("dry_matter"),
            vs_content=config.get("vs_content"),
            withdrawal=config.get("withdrawal", "fifo"),
            history_interval=config.get("history_interval", 1.0),
        )

        # Restore state if present
        if "state" in config:
            storage.initialize(config["state"])

        storage.inputs = config.get("inputs", [])
        storage.outputs = config.get("outputs", [])

        return storage
