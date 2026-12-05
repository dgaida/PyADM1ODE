# PyADM1ODE Simulation Model Creation Skill

This document provides the full API documentation for the public classes and methods used to create, connect, simulate, and analyze PyADM1ODE biogas plant models.

## SubstrateParams

```python
SubstrateParams
```

Complete characterization of one substrate for the ADM1 model.

Measured substrate properties (per ton or m³ of fresh matter)
-------------------------------------------------------------
name  : str    Human-readable label.
TS    : float  Total solids [kg/t FM]  (liquid substrates: kg/m³ FM)
NH4   : float  Ammonia nitrogen [kg N/m³ FM]
BGP   : float  Biogas potential [Nm³/t VS]  (reference)
BMP   : float  Biomethane potential [Nm³ CH₄/t VS]  (reference)

COD fractionation
-----------------
aXI    : Particulate inert fraction of degradable organic COD [-]
fOTSrf : Biodegradable fraction of crude fibre [-]
fsOTS  : VS fraction entering slow disintegration pool (XPS) [-]
ffOTS  : VS fraction entering fast disintegration pool (XPF) [-]
aSi    : Dissolved inert fraction of degradable organic COD [-]

Weender analysis (fractions of TS)
----------------------------------
fRF, fRP, fRFe, fRA : Crude fibre, protein, lipid, ash fractions [-]

Physical / chemical state
-------------------------
Temp : Temperature [°C]
pH   : pH [-]
KS43 : Acid capacity to pH 4.3 [mol/m³]
FFS  : Volatile fatty acids as acetic-acid equivalent [kg HAc/m³]

Economics
---------
cost : Substrate cost free plant [EUR/t FM]. Optional, default 0.

Optional measured parameters
----------------------------
The COD fractionation above (``aXI``, ``fOTSrf``, ``fsOTS``, ``ffOTS``,
``aSi``) is not measured directly. The parameters below are, and each one
replaces part of that fractionation when given. They are the parameters of
the legacy Gummersbach substrate library; see
:mod:`pyadm1.substrates.gummersbach` for its units and file schema.

NDF, ADL : Cell wall and lignin after van Soest [fraction of TS]. When
    both are given, the carbohydrates are split by the cell wall instead
    of the crude fibre: structural carbohydrates (``NDF - ADL``) enter the
    slow pool, non-fibre carbohydrates the fast pool, lignin is inert.
    ``fOTSrf`` is then not used and ``fsOTS`` / ``ffOTS`` only split
    protein and lipids.
ADF  : Acid detergent fibre [fraction of TS]. Stored, not used.
D_VS : Degradation level of the volatile solids [-]. With ``NDF`` and
    ``ADL`` it sets the degradable share of the structural carbohydrates
    (Koch et al. 2010); ``aXI`` and ``aSi`` are then not used.
Sac, Spro, Sbu, Sva : Acetic, propionic, butyric and valeric acid
    [kg/m³]. When at least one is given they replace ``FFS``.
TAC  : Titrated acid capacity to pH 4.3 [mol/m³]. Replaces ``KS43``; the
    acid anions titrated along with the bicarbonate are subtracted.
COD_S : COD of the filtrate [kgCOD/m³]. What exceeds the acids and the
    soluble inerts is already disintegrated and enters the hydrolysable
    pools ``X_S_*``.
SIin : Soluble inert COD [kgCOD/m³]. Replaces the ``aSi`` share and is
    taken out of the inert COD.
X_bac, X_meth : Living bacteria and methanogens [kgCOD/m³]. Taken out of
    the disintegration pools, so the total COD is unchanged.
NDICP : Neutral detergent insoluble crude protein [fraction of TS]: the
    protein bound in the cell wall (Licitra et al. 1996). Needs ``NDF``
    and ``ADL``. It enters the slow pool, the remaining protein the fast
    pool, and it is taken out of the structural carbohydrates, as in the
    non-fibre carbohydrates of NRC (2001). ``fsOTS`` / ``ffOTS`` then only
    split the lipids.

Inert share from a measured methane potential
---------------------------------------------
``aXI`` (or ``D_VS``) can be fitted to a methane potential measured in a
batch test with :func:`fit_degradability_to_bmp`; the substrate loaders do
so when a file gives ``BMP`` but neither ``aXI`` nor ``D_VS``.

Classification
--------------
substrate_class : Remuneration class of the substrate as free text, e.g.
    ``"Mais (GPS) (EK I)"`` after the German EEG 2012 / BiomasseV. Not used
    by the model; a manure class selects the manure defaults of the
    measured schema. Optional.

### Methods for SubstrateParams

#### __init__

```python
__init__(self, name: 'str', TS: 'float', NH4: 'float', BGP: 'float', BMP: 'float', aXI: 'float', fOTSrf: 'float', fsOTS: 'float', ffOTS: 'float', aSi: 'float', fRF: 'float', fRP: 'float', fRFe: 'float', fRA: 'float', Temp: 'float', pH: 'float', KS43: 'float', FFS: 'float', roh_CH: 'float' = 1550.0, roh_PR: 'float' = 1370.0, roh_LI: 'float' = 920.0, roh_MI: 'float' = 2420.0, roh_AC: 'float' = 1050.0, roh_H2O: 'float' = 1000.0, M_Xch: 'float' = 0.9375, M_Xpr: 'float' = 0.7736, M_Xli: 'float' = 0.3474137931034483, M_Sac: 'float' = 0.9375, M_Spro: 'float' = 0.6607142857142857, M_Sbu: 'float' = 0.55, M_Sva: 'float' = 0.49038461538461536, M_Sh2: 'float' = 0.125, M_XB: 'float' = 0.7637613793103447, MP_CH: 'float' = 0.5, MP_PR: 'float' = 0.71, MP_LI: 'float' = 0.68, MP_AC: 'float' = 0.5, V_m: 'float' = 0.022413, CH4_cod_2_mol: 'float' = 64.0, Kw_35: 'float' = 1e-14, N_aa: 'float' = 0.0076475885714285706, Kava: 'float' = 1.3803842646028839e-05, Kabu: 'float' = 1.5135612484362071e-05, Kapro: 'float' = 1.3182567385564074e-05, Kaac: 'float' = 1.7378008287493764e-05, Kaco2_35: 'float' = 4.466835921509635e-07, Kain_35: 'float' = 5.623413251903491e-10, cost: 'float' = 0.0, NDF: 'float | None' = None, ADF: 'float | None' = None, ADL: 'float | None' = None, D_VS: 'float | None' = None, Sac: 'float | None' = None, Spro: 'float | None' = None, Sbu: 'float | None' = None, Sva: 'float | None' = None, TAC: 'float | None' = None, COD_S: 'float | None' = None, SIin: 'float | None' = None, X_bac: 'float' = 0.0, X_meth: 'float' = 0.0, M_Xlig: 'float' = 0.6396551724137931, NDICP: 'float | None' = None, substrate_class: 'str | None' = None) -> None
```

Initialize self.  See help(type(self)) for accurate signature.

## SubstrateRegistry

```python
SubstrateRegistry
```

Discovers and lazy-loads substrate files from a directory.

Supported file formats: YAML (canonical), XML, TOML. When the same
substrate ID is present in multiple formats, lookup priority is
``.yaml > .yml > .xml > .toml``.

Usage
-----
>>> registry = SubstrateRegistry()
>>> print(registry.available())
['cattle_manure', 'maize_silage_milk_ripeness', 'swine_manure']
>>> sub = registry.get("swine_manure")

### Methods for SubstrateRegistry

#### __init__

```python
__init__(self, data_dir: 'str | Path | None' = None, xml_dir: 'str | Path | None' = None) -> 'None'
```

Initialize self.  See help(type(self)) for accurate signature.

#### available

```python
available(self) -> 'list[str]'
```

Return substrate IDs (file stems) found in the directory.

#### get

```python
get(self, substrate_id: 'str') -> 'SubstrateParams'
```

Return the substrate with the given ID, loading it on first access.

#### load_all

```python
load_all(self) -> 'dict[str, SubstrateParams]'
```

Load every substrate file in the directory.

## Feedstock

```python
Feedstock
```

Computes ADM1 influent concentrations from substrate characterization.

Accepts either a single substrate (``SubstrateParams``, XML path, or bare
XML stem ID) or a list of substrates for co-digestion.  In multi-substrate
mode the influent DataFrame is generated from a volumetric-flow-weighted
blend of per-substrate concentrations.

Usage (single substrate)
------------------------
>>> from pyadm1 import Feedstock
>>> fs = Feedstock("maize_silage_milk_ripeness", feeding_freq=48, total_simtime=60)
>>> df = fs.get_influent_dataframe(Q=15.0)

Usage (co-digestion, up to 10 substrates)
-----------------------------------------
>>> fs = Feedstock(
...     ["maize_silage_milk_ripeness", "swine_manure"],
...     feeding_freq=24,
...     total_simtime=160,
... )
>>> Q = [11.4, 6.1, 0, 0, 0, 0, 0, 0, 0, 0]  # m³/d, up to 10 slots
>>> df = fs.get_influent_dataframe(Q=Q)

### Methods for Feedstock

#### __init__

```python
__init__(self, substrates: '_SubstrateInput | Sequence[_SubstrateInput] | None' = None, feeding_freq: 'int' = 48, total_simtime: 'int' = 60, simba_q_convention: 'bool' = True) -> 'None'
```

Parameters
----------
substrates : SubstrateParams | str | Path | list of those, optional
    A single substrate object/file path/ID, or a list of substrates
    to co-digest.  When ``None`` (the default), every substrate file
    under ``data/substrates/`` is loaded, ordered by the canonical
    default in :data:`_DEFAULT_SUBSTRATE_ORDER` (frequently-used
    substrates first, then variants; unknown IDs are appended in
    alphabetical order). Handy for demos and tests where the exact
    mix doesn't matter; pass an explicit list whenever the index
    of ``Q`` must be stable across releases.
feeding_freq : int
    Time between feeding events [hours].
total_simtime : int
    Total simulation duration [days].
simba_q_convention : bool, default True
    How to interpret ``Q`` in ``get_influent_dataframe(Q=...)``.

    * ``True`` (default, ADM1da convention): each ``Q_i``  
      [m³/d] is interpreted as a mass-equivalent flow.  Internally
      ``Q_actual_i = Q_input_i · 1000 / ρ_FM_i``.  For liquid
      substrates (TS < 200) this is a no-op (ρ_FM = 1000 by
      convention).  For solid substrates (e.g. maize silage) this
      produces a slightly smaller actual liquid volume.  
    * ``False``: ``Q`` is taken literally as the actual liquid  
      volume added to the reactor [m³/d].

#### actual_Q

```python
actual_Q(self, Q: 'float | Sequence[float]') -> 'list[float]'
```

Return per-substrate actual liquid volume flows [m³/d].

Applies the ADM1da mass-to-volume conversion when
``simba_q_convention=True``; otherwise returns *Q* unchanged.

#### blended_concentrations

```python
blended_concentrations(self, Q: 'float | Sequence[float]') -> 'dict'
```

Volumetric-flow-weighted influent concentrations (no Q field).

#### blended_density

```python
blended_density(self, Q: 'float | Sequence[float]') -> 'float'
```

Volumetric-flow-weighted fresh-matter density [kg/m³].

#### blended_vs_content

```python
blended_vs_content(self, Q: 'float | Sequence[float]') -> 'float'
```

Volumetric-flow-weighted VS content [kg VS/m³].

#### bmp_theoretical

```python
bmp_theoretical(self, index: 'int' = 0) -> 'float'
```

Theoretical biomethane potential of the i-th substrate [Nm³ CH₄/t VS].

#### calc_substrate_costs

```python
calc_substrate_costs(self, Q: 'float | Sequence[float] | Sequence[Sequence[float]]', dt: 'float' = 1.0) -> 'dict'
```

Substrate costs for a given feed.

Works on any feed record: the configured rates, a feed log, a measured
flow from a sensor or an estimate. For the costs of a simulated plant
see :meth:`BiogasPlant.get_substrate_costs`, which applies this to the
feed the digesters actually received.

Parameters
----------
Q : sequence of float, or sequence of such sequences
    Feed rates per substrate, in the unit of ``Q_substrates``. Either
    one set of rates held for ``dt`` days, or a time series with one
    row per interval of ``dt`` days.
dt : float, default 1.0
    Length of the interval each set of rates applies to [d].

Returns
-------
dict
    ``total`` [EUR], ``by_substrate`` ({id: EUR}) and ``mass_t``
    ({id: t FM fed}).

#### get_influent_dataframe

```python
get_influent_dataframe(self, Q: 'float | Sequence[float]') -> 'pd.DataFrame'
```

Generate an ADM1 influent DataFrame for the full simulation period.

Substrate concentrations are constant in time (steady-state feed
composition assumption).  Pass the result to
``ADM1.set_influent_dataframe()``.

#### header

```python
header(self) -> 'list[str]'
```

Names of ADM1 input stream columns.

#### mass_flows

```python
mass_flows(self, Q: 'float | Sequence[float]') -> 'list[float]'
```

Per-substrate fresh-matter mass flows [t/d] for feed rates *Q*.

#### set_substrate_costs

```python
set_substrate_costs(self, costs: 'dict[str, float]') -> 'None'
```

Set or override substrate costs [EUR/t FM].

Costs may also be given as ``cost:`` in the substrate definition file;
this overrides them for this feedstock only.

Parameters
----------
costs : dict
    ``{substrate_id: cost}``. Substrates not listed keep their cost.

#### simtime

```python
simtime(self) -> 'np.ndarray'
```

Simulation time array [days].

#### total_cod

```python
total_cod(self, index: 'int' = 0) -> 'float'
```

Total COD concentration of the i-th substrate [kg COD/m³].

#### vs_content

```python
vs_content(self, index: 'int' = 0) -> 'float'
```

Volatile-solids content of the i-th substrate [kg VS/m³].

## Connection

```python
Connection
```

Represents a connection between two components.

A connection defines a directed link from one component to another,
specifying what type of flow or signal is being transferred.

Attributes:
    from_component (str): Source component ID.
    to_component (str): Target component ID.
    connection_type (str): Type of connection.

Example:
    >>> conn = Connection("digester_1", "chp_1", "gas")
    >>> config = conn.to_dict()

### Methods for Connection

#### __init__

```python
__init__(self, from_component: 'str', to_component: 'str', connection_type: 'str' = 'default', split_fraction: 'float' = 1.0)
```

Initialize connection.

Args:
    from_component (str): Source component ID.
    to_component (str): Target component ID.
    connection_type (str): Type of connection (e.g., 'liquid', 'gas',
        'heat', 'power'). Defaults to "default".
    split_fraction (float): Share of the source's effluent that travels
        along this edge, 0..1. Defaults to 1.0, which reproduces the
        historical behaviour (every downstream component sees the full
        flow). Use it when one stream is split, e.g. a separator that
        recirculates part of its press water to the digester and sends
        the rest to the store.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'Connection'
```

Create from dictionary.

Args:
    config (Dict[str, Any]): Dictionary with 'from', 'to', and
        optional 'type' keys.

Returns:
    Connection: New connection instance.

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize to dictionary.

Returns:
    Dict[str, Any]: Dictionary representation of the connection.

## ConnectionManager

```python
ConnectionManager
```

Manages connections between components in a biogas plant.

The ConnectionManager handles connection validation, dependency resolution,
and provides utilities for analyzing component relationships.

Attributes:
    connections (List[Connection]): List of all connections.

Example:
    >>> manager = ConnectionManager()
    >>> manager.add_connection(Connection("dig1", "chp1", "gas"))
    >>> deps = manager.get_dependencies("chp1")
    >>> print(deps)  # ['dig1']

### Methods for ConnectionManager

#### __init__

```python
__init__(self)
```

Initialize an empty connection manager.

#### add_connection

```python
add_connection(self, connection: 'Connection') -> 'None'
```

Add a connection to the manager.

Args:
    connection (Connection): Connection to add.

Raises:
    ValueError: If connection already exists.

#### clear

```python
clear(self) -> 'None'
```

Remove all connections.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'ConnectionManager'
```

Create ConnectionManager from dictionary.

Args:
    config (Dict[str, Any]): Dictionary with 'connections' key.

Returns:
    ConnectionManager: New manager with loaded connections.

#### get_all_connections

```python
get_all_connections(self) -> 'list[Connection]'
```

Get all connections.

Returns:
    List[Connection]: List of all connections.

#### get_connected_components

```python
get_connected_components(self, component_id: 'str') -> 'set[str]'
```

Get all components connected to the given component (directly or indirectly).

Args:
    component_id (str): Starting component ID.

Returns:
    Set[str]: Set of connected component IDs.

#### get_connections_from

```python
get_connections_from(self, component_id: 'str') -> 'list[Connection]'
```

Get all connections originating from a component.

Args:
    component_id (str): Component ID.

Returns:
    List[Connection]: List of outgoing connections.

#### get_connections_to

```python
get_connections_to(self, component_id: 'str') -> 'list[Connection]'
```

Get all connections terminating at a component.

Args:
    component_id (str): Component ID.

Returns:
    List[Connection]: List of incoming connections.

#### get_dependencies

```python
get_dependencies(self, component_id: 'str') -> 'list[str]'
```

Get all components that the given component depends on.

Args:
    component_id (str): Component ID.

Returns:
    List[str]: List of component IDs that this component depends on.

#### get_dependents

```python
get_dependents(self, component_id: 'str') -> 'list[str]'
```

Get all components that depend on the given component.

Args:
    component_id (str): Component ID.

Returns:
    List[str]: List of component IDs that depend on this component.

#### get_execution_order

```python
get_execution_order(self, component_ids: 'list[str]') -> 'list[str]'
```

Determine execution order based on dependencies (topological sort).

Args:
    component_ids (List[str]): List of all component IDs.

Returns:
    List[str]: Component IDs in execution order.

Raises:
    ValueError: If circular dependencies are detected.

#### has_circular_dependency

```python
has_circular_dependency(self, component_ids: 'list[str]') -> 'bool'
```

Check if there are circular dependencies.

Args:
    component_ids (List[str]): List of component IDs to check.

Returns:
    bool: True if circular dependencies exist, False otherwise.

#### remove_connection

```python
remove_connection(self, from_component: 'str', to_component: 'str', connection_type: 'str | None' = None) -> 'bool'
```

Remove a connection.

Args:
    from_component (str): Source component ID.
    to_component (str): Target component ID.
    connection_type (Optional[str]): Connection type. If None, removes
        all connections between the components.

Returns:
    bool: True if at least one connection was removed, False otherwise.

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize all connections to dictionary.

Returns:
    Dict[str, Any]: Dictionary with connection data.

#### validate_connections

```python
validate_connections(self, component_ids: 'list[str]') -> 'list[str]'
```

Validate all connections and return list of issues.

Args:
    component_ids (List[str]): List of valid component IDs.

Returns:
    List[str]: List of validation error messages. Empty if all valid.

## BiogasPlant

```python
BiogasPlant
```

Complete biogas plant model with multiple components.

Manages component lifecycle, connections, and simulation.
Supports JSON-based configuration.

Attributes:
    plant_name (str): Name of the biogas plant.
    components (Dict[str, Component]): Dictionary of all plant components.
    connections (List[Connection]): List of connections between components.
    simulation_time (float): Current simulation time in days.

Example:
    >>> from pyadm1 import Feedstock, BiogasPlant
    >>> from pyadm1.components.biological import Digester
    >>>
    >>> feedstock = Feedstock(["maize_silage_milk_ripeness", "swine_manure"], feeding_freq=24)
    >>> plant = BiogasPlant("My Plant")
    >>> digester = Digester("dig1", feedstock, V_liq=1200, V_gas=216, T_ad=315.15)
    >>> plant.add_component(digester)
    >>> plant.initialize()

### Methods for BiogasPlant

#### __init__

```python
__init__(self, plant_name: 'str' = 'Biogas Plant', T_ambient: 'float' = 288.15, T_ground: 'float' = 283.15)
```

Initialize biogas plant.

Args:
    plant_name (str): Name of the plant. Defaults to "Biogas Plant".
    T_ambient (float): Ambient temperature in K, handed to every
        heating system on each step. Defaults to 288.15 (15 °C). The
        attribute may be reassigned between steps, e.g. to follow a
        weather time series.
    T_ground (float): Soil temperature in K, handed to every heating
        system alongside ``T_ambient``. The floor slab of a digester
        with k-values loses heat against it. Defaults to 283.15
        (10 °C), roughly constant over the year below the slab.

#### add_component

```python
add_component(self, component: 'Component') -> 'None'
```

Add a component to the plant.

Args:
    component (Component): Component to add to the plant.

Raises:
    ValueError: If component with same ID already exists.

#### add_connection

```python
add_connection(self, connection: 'Connection') -> 'None'
```

Add a connection between components.

Args:
    connection (Connection): Connection to add.

A connection without a type (``"default"``) between two components
whose link can only mean one thing gets that type, e.g. digester to
digester becomes ``"liquid"``. A connection that already exists is
skipped with a warning, because a second identical edge would count
its flow twice.

Raises:
    ValueError: If source or target component not found.

#### from_json

```python
from_json(filepath: 'str', feedstock: 'Feedstock | None' = None) -> 'BiogasPlant'
```

Load plant configuration from JSON file.

Args:
    filepath (str): Path to JSON file.
    feedstock (Optional[Feedstock]): Feedstock object for digesters.
        Required if plant has digesters.

Returns:
    BiogasPlant: Loaded plant model.

Raises:
    ValueError: If feedstock is None but plant contains digesters.

#### get_electricity_balance

```python
get_electricity_balance(self) -> 'dict[str, Any]'
```

Electricity produced and consumed by the plant at the current step.

Production is the gross ``P_el`` of every CHP. Consumption is the
``P_consumed`` every component reports: mixers, pumps, feeders,
separators, biogas upgrading and the CHP's own auxiliaries.

Returns:
    Dict[str, Any]: ``P_el_produced``, ``P_el_consumed``, ``P_el_net``
        [kW], ``own_consumption_fraction`` (consumed / produced, 0 when
        nothing is produced), ``consumers`` ({component_id: kW}) and the
        cumulative ``energy_produced_kwh`` / ``energy_consumed_kwh`` /
        ``energy_net_kwh``.

#### get_substrate_costs

```python
get_substrate_costs(self) -> 'dict[str, Any]'
```

Substrate costs of the operation so far, from the simulated feed.

Every ``step()`` adds what the digesters actually received, priced with
the ``cost`` [EUR/t FM] of each substrate. For costs from a measured or
estimated feed instead, use :meth:`Feedstock.calc_substrate_costs`.

Returns:
    Dict[str, Any]: ``total`` [EUR], ``by_substrate`` ({id: EUR}),
        ``mass_t`` ({id: t FM}) and ``specific_cost`` [EUR/t FM]
        (total cost per tonne fed, 0 when nothing was fed).

#### get_summary

```python
get_summary(self) -> 'str'
```

Get human-readable summary of plant configuration.

Returns:
    str: Summary text with components and connections.

#### initialize

```python
initialize(self) -> 'None'
```

Initialize all components.

Note: Most components auto-initialize in their constructor.
This method is kept for compatibility and to ensure any
components that need explicit initialization are handled.

#### simulate

```python
simulate(self, duration: 'float', dt: 'float' = 0.041666666666666664, save_interval: 'float | None' = None) -> 'list[dict[str, Any]]'
```

Run simulation for specified duration.

Args:
    duration (float): Simulation duration in days.
    dt (float): Time step in days. Defaults to 1 hour (1/24 day).
    save_interval (Optional[float]): Interval for saving results in days.
        If None, saves every step.

Returns:
    List[Dict[str, Any]]: Simulation results at each saved time point.
        Each entry contains 'time' and 'components' with component results.

Example:
    >>> results = plant.simulate(duration=30, dt=1/24, save_interval=1.0)
    >>> print(f"Simulated {len(results)} time points")

#### step

```python
step(self, dt: 'float') -> 'dict[str, dict[str, Any]]'
```

Perform one simulation time step for all components.

This uses a multi-pass execution model:  
1. Execute everything that is not part of the gas train (digesters,  
   feed chain, mixers, pumps, separators, sensors, ...).  
2. Execute every gas storage once, with the production of its  
   digesters and the demand of all its consumers (CHPs, upgrading
   units) known up front.  
3. Execute the consumers with the gas they were actually supplied,  
   then the heating systems with the CHP heat now available.  
4. Execute the flares with the gas the storages vented and the  
   upgrading units could not take.

Every component is stepped exactly once per plant step.

Args:
    dt (float): Time step in days.

Returns:
    Dict[str, Dict[str, Any]]: Results from all components.

#### to_graph

```python
to_graph(self) -> 'Graph'
```

Build the typed component/connection graph for this plant.

Serializes the plant exactly like the LLM benchmark does (the
``components`` / ``connections`` dict produced by ``to_dict``) and
normalizes it into the benchmark ``Graph`` data model. The returned
graph has one ``Node`` per component (keyed by component id, carrying
its ``component_type`` and serialized scalar parameters) and one
``Edge`` per connection (``liquid`` / ``gas`` / ``heat``).

Returns:
    Graph: Graph with ``nodes`` (Dict[str, Node]) and ``edges``
        (List[Edge]), identical to what ``normalize_candidate`` builds
        in the benchmark.

#### to_json

```python
to_json(self, filepath: 'str') -> 'None'
```

Save plant configuration to JSON file.

Args:
    filepath (str): Path to JSON file.

#### visualize_graph

```python
visualize_graph(self, output_path: 'str | None' = None, dpi: 'int' = 150, title: 'str | None' = None) -> 'str'
```

Render the plant graph (see :meth:`to_graph`) to a PNG file.

Mirrors the Mermaid ``flowchart LR`` style used for the benchmark
dataset: components are drawn as rounded boxes laid out left-to-right by
process depth, liquid connections as solid labelled arrows and gas
connections as dotted labelled arrows (heat as dashed). Unlike the
dataset diagrams, no dataset-specific annotations (obligations,
confidences, reference ids) are shown -- only the plant's own
components and connections.

Args:
    output_path (Optional[str]): Target PNG path. Defaults to
        ``output/<plant_name>_graph.png`` in the current working
        directory.
    dpi (int): Resolution of the saved figure.
    title (Optional[str]): Figure title. ``None`` (default) shows no
        title.

Returns:
    str: Path to the written PNG file.

## PlantConfigurator

```python
PlantConfigurator
```

High-level configurator for building biogas plants.

Provides convenient methods for adding components with sensible defaults
and automatic setup of common configurations (gas storage attached to
digesters, flare attached to CHP, etc.).

### Methods for PlantConfigurator

#### __init__

```python
__init__(self, plant: 'BiogasPlant', feedstock: 'Feedstock | None' = None)
```

Parameters
----------
plant : BiogasPlant
    Plant instance to configure.
feedstock : Feedstock, optional
    Feedstock used by all digesters added through this configurator.
    May be omitted to lay out the plant first and supply the substrates
    later via :meth:`set_feedstock` -- useful when the structure is
    known before the feed is. Digesters built without a feedstock can
    be created and initialized, but not simulated until one is attached.

#### add_bgaa

```python
add_bgaa(self, bgaa_id: 'str', capacity_m3h: 'float' = 500.0, ch4_recovery: 'float' = 0.98, ch4_content_in: 'float' = 0.55, ch4_content_out: 'float' = 0.97, name: 'str | None' = None) -> 'BiogasUpgrading'
```

Add a biogas upgrading unit (Biogasaufbereitungsanlage) to the plant.

Automatically creates and connects an emergency flare downstream of
the BGAA for capacity overflow (``{bgaa_id}_flare``).

#### add_chp

```python
add_chp(self, chp_id: 'str', P_el_nom: 'float' = 500.0, eta_el: 'float' = 0.4, eta_th: 'float' = 0.45, name: 'str | None' = None) -> 'CHP'
```

Add a CHP unit to the plant.

Automatically creates and connects a safety flare downstream of the CHP.

#### add_digester

```python
add_digester(self, digester_id: 'str', V_liq: 'float' = 1050.0, V_gas: 'float' = 150.0, T_ad: 'float' = 315.15, name: 'str | None' = None, Q_substrates: 'list | None' = None, k_L_a: 'float | None' = None, adm1_state: 'list | None' = None, dynamic_volume: 'bool' = False, initial_fill_fraction: 'float' = 1.0, outflow_time_constant: 'float' = 1.0, backend: 'str | None' = None, feedstock: 'Feedstock | None' = None, diameter: 'float | None' = None, roof_type: 'str' = 'membrane', k_wall: 'float | None' = None, k_roof: 'float | None' = None, k_ground: 'float | None' = None) -> 'tuple[Digester, str]'
```

Add an ADM1da digester to the plant.

The digester's steady-state initial state is derived from the attached
:class:`Feedstock`; the influent is blended from the feed rates of every step.
A gas storage is auto-created and connected.

When no feedstock is available (neither here nor on the configurator),
the digester is still created and initialized -- attach the substrates
later with :meth:`set_feedstock`. ``T_ad`` can be changed at any time
via :meth:`Digester.set_temperature`.

Parameters
----------
digester_id : str
    Unique identifier for this digester.
V_liq : float
    Liquid volume [m³] (default 1050).
V_gas : float
    Gas headspace volume [m³] (default 150).
T_ad : float
    Operating temperature [K] (default 315.15 = 42 °C).
name : str, optional
Q_substrates : list of float, optional
    Substrate feed rates, one entry per substrate of the feedstock.
    With the feedstock's default ``simba_q_convention=True`` the
    values are tonnes of fresh matter per day [t FM/d]; otherwise
    they are volume flows [m³/d].
k_L_a : float, optional
    Override of the gas–liquid mass-transfer coefficient [1/d].
adm1_state : list of float, optional
    41-element initial state vector.  When supplied, replaces the
    auto-built steady-state vector.
dynamic_volume : bool, default False
    Enable a dynamic sludge-volume balance
    ``dV/dt = Q_in − Q_out − q_S,loss``, with ``Q_out`` from an
    overflow weir at ``V_liq``. When False, sludge volume stays
    constant.
initial_fill_fraction : float, default 1.0
    Starting sludge fill as a fraction of ``V_liq``. Only used when
    ``dynamic_volume=True``. Set below 1.0 to simulate a partially-
    filled startup transient.
outflow_time_constant : float, default 1.0
    Overflow-weir time constant ``τ_out`` [d]. Only used when
    ``dynamic_volume=True``.
backend : str, optional
    ADM1 right-hand-side backend, ``"numpy"`` (default) or ``"torch"``
    (differentiable, same values). ``None`` uses the process-wide
    default (see :func:`pyadm1.set_default_adm1_backend`).
feedstock : Feedstock, optional
    Per-digester feedstock. Falls back to the configurator's feedstock,
    which may itself be ``None``.
diameter : float, optional
    Inner tank diameter [m]. Estimated from ``V_liq + V_gas`` when
    omitted; the tank heights are always derived from it.
roof_type : str, default "membrane"
    Roof construction: ``"membrane"``, ``"concrete"``, ``"steel"`` or
    ``"open"``.
k_wall, k_roof, k_ground : float, optional
    U-values of wall, roof and floor slab [W/(m²·K)]. When set, the
    digester derives its heat loss coefficient from them; a heating
    system attached via ``add_heating(..., digester_id=...)`` uses it.

Returns
-------
(Digester, str)
    The created digester and a one-line description of how the
    initial state was determined.

#### add_feeder

```python
add_feeder(self, feeder_id: 'str', digester_id: 'str', substrate: 'int | str', storage_id: 'str | None' = None, Q_setpoint: 'float | None' = None, name: 'str | None' = None, feedstock: 'Feedstock | None' = None, **feeder_kwargs: 'Any') -> 'Feeder'
```

Add a feeder that doses one substrate into a digester.

Closes the chain storage -> feeder -> digester: the feeder is limited
by the stock of its storage, the storage is drawn down by what the
feeder actually doses, and the digester's substrate slot follows that
dosed flow (including dosing noise and blockages) instead of the
configured rate.

Parameters
----------
feeder_id : str
    Unique identifier for this feeder.
digester_id : str
    Digester that is fed.
substrate : int or str
    Slot index or substrate ID within the feedstock.
storage_id : str, optional
    Substrate storage the feeder draws from. Without one the supply
    is unlimited.
Q_setpoint : float, optional
    Feed rate, in the unit of the digester's ``Q_substrates``.
    Defaults to the rate configured for that slot on the digester.
name : str, optional
feedstock : Feedstock, optional
    Falls back to the digester's, then the configurator's feedstock.
**feeder_kwargs
    Further :class:`Feeder` arguments (``feeder_type``, ``Q_max``,
    ``specific_energy``, ``enable_dosing_noise``, ...).

#### add_heating

```python
add_heating(self, heating_id: 'str', target_temperature: 'float' = 315.15, heat_loss_coefficient: 'float | None' = None, name: 'str | None' = None, digester_id: 'str | None' = None) -> 'HeatingSystem'
```

Add a heating system to the plant.

Parameters
----------
heating_id : str
    Unique identifier for this heating system.
target_temperature : float
    Setpoint [K] (default 315.15 = 42 °C, matching the ``T_ad`` default
    of :meth:`add_digester`). Pass it explicitly whenever the digester
    runs at a different temperature -- the two are not linked.
heat_loss_coefficient : float, optional
    Heat loss coefficient (UA) [kW/K]. An explicit value always wins.
    When omitted, the value the connected digester derives from its
    k-values is used, else 0.5 kW/K.
name : str, optional
digester_id : str, optional
    Digester this system heats. Connects the two so the heating
    receives the digester's temperature, substrate feed (for the
    process-heat term) and heat loss coefficient. Without it only
    the flat heat-loss term is computed.

#### add_mixer

```python
add_mixer(self, mixer_id: 'str', digester_id: 'str', mixer_type: 'str' = 'propeller', mixing_intensity: 'str' = 'medium', name: 'str | None' = None, **mixer_kwargs: 'Any') -> 'Mixer'
```

Add a mixer to a digester.

The tank geometry is taken from the digester instead of being
estimated a second time: ``tank_volume`` is its liquid volume,
``tank_diameter`` its diameter and ``tank_height`` its sludge level.
The two are connected, so the mixer follows the digester's
temperature and total solids on every step (both change the
viscosity, and with it the mixing power).

Parameters
----------
mixer_id : str
    Unique identifier for this mixer.
digester_id : str
    Digester the mixer is installed in.
mixer_type : str
    ``"propeller"``, ``"paddle"`` or ``"jet"``.
mixing_intensity : str
    ``"low"``, ``"medium"`` or ``"high"``.
name : str, optional
**mixer_kwargs
    Further :class:`Mixer` arguments (``power_installed``,
    ``impeller_diameter``, ``on_time_fraction``, ``fluid_viscosity``,
    ...). The three tank arguments may not be overridden.

#### add_substrate_storage

```python
add_substrate_storage(self, storage_id: 'str', substrate: 'int | str', capacity: 'float' = 1000.0, initial_level: 'float | None' = None, storage_type: 'str' = 'bunker_silo', substrate_type: 'str' = 'corn_silage', name: 'str | None' = None, feedstock: 'Feedstock | None' = None, **storage_kwargs: 'Any') -> 'SubstrateStorage'
```

Add a storage for one substrate of the feedstock.

Density, dry matter and volatile solids come from the substrate
definition instead of the storage's typical-value table. The inventory
is kept in tonnes of fresh matter.

Parameters
----------
storage_id : str
    Unique identifier for this storage.
substrate : int or str
    Slot index or substrate ID within the feedstock.
capacity : float
    Capacity [t FM] (default 1000).
initial_level : float, optional
    Starting stock [t FM]. When omitted the stock is unlimited: the
    feeder always gets what it asks for and no refills are needed.
    Give a number to track the inventory.
storage_type : str
    ``"bunker_silo"``, ``"vertical_silo"``, ``"clamp"``,
    ``"above_ground_tank"``, ...
substrate_type : str
    Category of the storage's loss model (``"corn_silage"``,
    ``"manure_liquid"``, ...); it no longer decides density or solids.
name : str, optional
feedstock : Feedstock, optional
    Falls back to the configurator's feedstock.
**storage_kwargs
    Further :class:`SubstrateStorage` arguments (``degradation_rate``,
    ``temperature``).

#### auto_connect_chp_to_heating

```python
auto_connect_chp_to_heating(self, chp_id: 'str', heating_id: 'str') -> 'None'
```

Connect CHP → heating with heat flow.

#### auto_connect_digester_to_bgaa

```python
auto_connect_digester_to_bgaa(self, digester_id: 'str', bgaa_id: 'str') -> 'None'
```

Connect digester gas storage → BGAA.

#### auto_connect_digester_to_chp

```python
auto_connect_digester_to_chp(self, digester_id: 'str', chp_id: 'str') -> 'None'
```

Connect digester → gas_storage → chp.

#### auto_connect_digester_to_heating

```python
auto_connect_digester_to_heating(self, digester_id: 'str', heating_id: 'str') -> 'None'
```

Connect digester → heating so temperature, feed and UA reach the heating.

#### connect

```python
connect(self, from_component: 'str', to_component: 'str', connection_type: 'str' = 'default', split_fraction: 'float' = 1.0) -> 'Connection'
```

Connect two components.

``split_fraction`` (0..1) sends only part of the source's effluent along
this edge — e.g. a separator that recirculates 60 % of its press water
into the digester and passes the rest to the store. The default 1.0
keeps the previous behaviour: every downstream component sees the full
flow.

#### create_single_stage_plant

```python
create_single_stage_plant(self, digester_config: 'dict[str, Any] | None' = None, chp_config: 'dict[str, Any] | None' = None, heating_config: 'dict[str, Any] | None' = None, auto_connect: 'bool' = True) -> 'dict[str, Any]'
```

Create a complete single-stage plant configuration.

#### create_two_stage_plant

```python
create_two_stage_plant(self, hydrolysis_config: 'dict[str, Any] | None' = None, digester_config: 'dict[str, Any] | None' = None, chp_config: 'dict[str, Any] | None' = None, heating_configs: 'list | None' = None, auto_connect: 'bool' = True) -> 'dict[str, Any]'
```

Create a two-stage plant: hydrolysis pre-tank → main fermenter.

The hydrolysis stage is just another :class:`Digester` instance with
a higher temperature and shorter HRT — there is no separate
``Hydrolysis`` class.

#### set_feedstock

```python
set_feedstock(self, feedstock: 'Feedstock', digester_ids: 'list[str] | None' = None, Q_substrates: 'dict[str, list] | None' = None, rebuild_state: 'bool' = True) -> 'list[str]'
```

Attach a feedstock to this configurator and wire it into digesters.

Complements the optional ``feedstock`` constructor argument: build the
plant structure first, add the substrates once they are known.

Parameters
----------
feedstock : Feedstock
    Feedstock to attach. Also becomes the default for digesters added
    afterwards.
digester_ids : list of str, optional
    Restrict the update to these digesters. Defaults to every digester
    in the plant.
Q_substrates : dict, optional
    Per-digester feed rates ``{digester_id: [m³/d, ...]}``. Digesters
    not listed keep their current rates.
rebuild_state : bool, default True
    Re-derive each digester's pre-inoculated steady state from the new
    blend.

Returns
-------
list of str
    IDs of the digesters that were updated.

## Digester

```python
Digester
```

ADM1da digester component (41-state).

Encapsulates a digester's geometry and the
underlying :class:`pyadm1.core.adm1.ADM1` instance.  The same component
class is used for hydrolysis pre-tanks, main fermenters and post-digesters
— the operating temperature and HRT determine the dominant biochemistry.

Parameters
----------
component_id : str
    Unique identifier for this component.
feedstock : Feedstock or None
    Feedstock used to derive the influent.  May be ``None`` if you intend
    to drive the digester exclusively via ``set_influent_dataframe`` on
    the underlying :class:`ADM1` instance.
V_liq, V_gas, T_ad : float
    Reactor liquid volume [m³], gas headspace [m³], temperature [K]. When
    ``dynamic_volume=True``, ``V_liq`` is interpreted as the geometric
    maximum (the overflow-weir setpoint) and the actual sludge volume
    evolves with the mass balance.
name : str, optional
diameter : float, optional
    Inner tank diameter [m]. When omitted it is estimated from
    ``V_liq + V_gas`` assuming a cylinder with ``H = 0.4 * D``; the
    ``diameter_estimated`` attribute records which of the two applies.
    The heights (``height``, ``liquid_height``, ``roof_height``) are
    always derived from the diameter and the volumes.
roof_type : str, default "membrane"
    Roof construction, one of :data:`ROOF_TYPES`. Decides where the gas
    headspace sits: above the wall in a dome (``membrane``) or inside the
    cylinder under a flat cover (``concrete``, ``steel``). ``open`` tanks
    have no headspace.
k_wall, k_roof, k_ground : float, optional
    Heat transfer coefficients (U-values) of wall, roof and floor slab
    [W/(m²·K)]. Together with the surface areas they give
    :attr:`heat_loss_coefficient`, which a connected
    :class:`HeatingSystem` uses instead of its flat default. A surface
    without a value contributes nothing; with all three omitted no
    coefficient is derived.
dynamic_volume : bool, default False
    Enable a dynamic sludge-volume balance
    ``dV/dt = Q_in − Q_out − q_S,loss``, with ``Q_out`` from an overflow
    weir at ``V_liq``. When False, sludge volume stays constant and
    ``Q_out = Q_in − q_S,loss`` enforces volume conservation.
initial_fill_fraction : float, default 1.0
    Starting sludge fill as a fraction of the geometric maximum. Only
    used when ``dynamic_volume=True``. Set below 1.0 to simulate a
    partially-filled startup transient.
outflow_time_constant : float, default 1.0
    Overflow-weir time constant ``τ_out`` [d]: ``Q_out = max(0, (V −
    V_max) / τ_out)``. Only used when ``dynamic_volume=True``. Steady-
    state sludge volume sits slightly above ``V_max`` at
    ``V_max + (Q_in − q_S,loss)·τ_out``.
backend : str, optional
        ADM1 right-hand-side backend, ``"numpy"`` (default) or ``"torch"``
        (differentiable, same values). ``None`` uses the process-wide
        default (see :func:`pyadm1.set_default_adm1_backend`).

### Methods for Digester

#### __init__

```python
__init__(self, component_id: 'str', feedstock, V_liq: 'float' = 1977.0, V_gas: 'float' = 304.0, T_ad: 'float' = 315.15, name: 'str | None' = None, dynamic_volume: 'bool' = False, initial_fill_fraction: 'float' = 1.0, outflow_time_constant: 'float' = 1.0, backend: 'str | None' = None, diameter: 'float | None' = None, roof_type: 'str' = 'membrane', k_wall: 'float | None' = None, k_roof: 'float | None' = None, k_ground: 'float | None' = None)
```

Initialize a component.

Parameters
----------
component_id : str
    Unique identifier for this component
component_type : ComponentType
    Type of component
name : Optional[str]
    Human-readable name (defaults to component_id)

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### apply_calibration_parameters

```python
apply_calibration_parameters(self, parameters: 'dict') -> 'None'
```

Apply calibration overrides to the underlying ADM1 model.

#### clear_calibration_parameters

```python
clear_calibration_parameters(self) -> 'None'
```

Clear all calibration overrides.

#### from_dict

```python
from_dict(config: 'dict[str, Any]', feedstock=None) -> 'Digester'
```

Reconstruct a Digester from a configuration dictionary.

#### get_calibration_parameters

```python
get_calibration_parameters(self) -> 'dict'
```

Return currently applied calibration parameters.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize the digester state.

Accepted keys in *initial_state*:

* ``adm1_state`` : list of 41 floats (full ADM1 state vector).  
  When omitted and ``Q_substrates`` is supplied with a
  :class:`Feedstock`, a pre-inoculated steady-state vector at pH 7
  is computed automatically from the blended influent.  
* ``Q_substrates`` : list of substrate feed rates [t FM/d].  These are  
  the starting rates only: the influent composition is blended from
  the feed rates of each step, so rates passed to :meth:`step` later
  change both flow and composition.  
* ``HRT`` : filtered hydraulic retention time [d] to continue from.  

#### set_feedstock

```python
set_feedstock(self, feedstock, Q_substrates: 'list | None' = None, rebuild_state: 'bool' = True) -> 'None'
```

Attach or replace the feedstock and wire the influent through.

The influent composition is always the blend of the attached
feedstock at the current ``Q_substrates``; it is recomputed on every
step, so a later change of the substrate mix reaches the model. This
method additionally drops an external influent DataFrame, updates the
feed rates and re-derives the initial state from the blend, so a
digester may be created without a feedstock and completed later.

Parameters
----------
feedstock : Feedstock
    The feedstock to attach.
Q_substrates : list of float, optional
    New substrate feed rates [t FM/d]. Keeps the current rates when omitted.
rebuild_state : bool, default True
    Re-derive the pre-inoculated steady state from the new blend.
    Set False to keep the current biological state.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### set_temperature

```python
set_temperature(self, T_ad: 'float', rebuild_state: 'bool' = False) -> 'None'
```

Change the operating temperature.

All temperature-dependent ADM1 constants (kinetics, inhibition, Henry
coefficients, gas pressures) are recomputed, and any calibration
overrides are re-applied on top.

Parameters
----------
T_ad : float
    New operating temperature [K].
rebuild_state : bool, default False
    When False the current biological state is kept and the reactor
    simply runs on at the new temperature -- the biology follows as a
    transient, which is what happens in a real plant. Set True to
    re-derive the pre-inoculated steady state at the new temperature
    instead; this discards the current state and needs a feedstock.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Integrate the ADM1 ODE by *dt* days and return outputs.

Inputs may include:  
  - ``Q_substrates`` : fresh substrate feed rates [t FM/d]; flow and  
    composition of the influent both follow these rates  
  - ``Q_in``         : effluent flow from an upstream digester [m³/d]  
  - ``state_in``     : 41-element state from upstream digester  

Returns a dict with ``Q_out``, ``state_out``, ``Q_gas``, ``Q_ch4``,
``Q_co2``, ``pH``, ``VFA``, ``TAC``, ``TS``, ``HRT``.

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize the digester to a configuration dictionary.

## Separator

```python
Separator
```

Solid-liquid separator for digestate processing.

Splits the effluent flow from a digester into a solid fraction (press
cake) and a liquid fraction (separated effluent) using a mass-balance
model.  Nutrient (N, P) partitioning between fractions is included.

Attributes:
    separator_type:       Mechanical type (SeparatorType enum).
    separation_efficiency: Fraction of total solids going to solid phase (0-1).
    ts_solid_target:      Target TS concentration in solid fraction [kg/m3].
    n_to_solid:           Fraction of input nitrogen transferred to solid (0-1).
    p_to_solid:           Fraction of input phosphorus transferred to solid (0-1).
    specific_energy:      Power demand per tonne of fresh-mass input [kWh/t FM].
    fluid_density:        Digestate density [kg/m3].

### Methods for Separator

#### __init__

```python
__init__(self, component_id: 'str', separator_type: 'str' = 'screw_press', separation_efficiency: 'float | None' = None, ts_solid_target: 'float | None' = None, n_to_solid: 'float | None' = None, p_to_solid: 'float | None' = None, specific_energy: 'float | None' = None, fluid_density: 'float' = 1020.0, name: 'str | None' = None)
```

Initialize separator component.

Args:
    component_id:         Unique identifier.
    separator_type:       One of "screw_press", "decanter",
                          "belt_press", "vibrating_screen".
    separation_efficiency: Override default solid-capture efficiency (0-1).
    ts_solid_target:      Override default solid-fraction TS [kg/m3].
    n_to_solid:           Override default N fraction to solid (0-1).
    p_to_solid:           Override default P fraction to solid (0-1).
    specific_energy:      Override default power demand [kWh/t FM].
    fluid_density:        Digestate density [kg/m3]. Default 1020.
    name:                 Human-readable display name.

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'Separator'
```

Create separator from dictionary.

Args:
    config: Configuration dictionary (from to_dict()).

Returns:
    Initialized Separator instance.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize separator state.

Args:
    initial_state: Optional dict with keys:  
        - 'total_solid_mass': cumulative solid output [kg]  
        - 'total_liquid_vol': cumulative liquid output [m3]  
        - 'energy_consumed':  cumulative energy use [kWh]  

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

Args:
    t:   Current simulation time [days].
    dt:  Time step [days].
    inputs: Dict with keys:  
        - 'Q_in'    [m3/d]    Influent flow (required, or from Q_out  
                               of connected Digester).  
        - 'Q_out'   [m3/d]    Alias for Q_in (Digester output key).  
        - 'TS_in'   [kg/m3]   Total solids concentration in influent.  
                               If omitted, estimated from ADM1 state.  
        - 'VS_in'   [kg/m3]   Volatile solids (optional, default 0.85*TS).  
        - 'TAN_in'  [kg/m3]   Total ammonium nitrogen (optional).  
        - 'TP_in'   [kg/m3]   Total phosphorus (optional).  
        - 'state_out' [list]  ADM1 state vector from upstream Digester.  
                               Used to estimate TS_in if not given.

Returns:
    Dict with keys:  
        - 'Q_liquid'   [m3/d]  Liquid fraction flow rate.  
        - 'Q_solid'    [m3/d]  Solid fraction flow rate.  
        - 'TS_liquid'  [kg/m3] TS in liquid fraction.  
        - 'TS_solid'   [kg/m3] TS in solid fraction (= ts_solid_target).  
        - 'VS_liquid'  [kg/m3] VS in liquid fraction.  
        - 'VS_solid'   [kg/m3] VS in solid fraction.  
        - 'TAN_liquid' [kg/m3] TAN in liquid fraction.  
        - 'TAN_solid'  [kg/m3] TAN in solid fraction.  
        - 'TP_liquid'  [kg/m3] Total P in liquid fraction.  
        - 'TP_solid'   [kg/m3] Total P in solid fraction.  
        - 'P_consumed' [kW]    Electrical power draw.  
        - 'separation_efficiency' [-] Active efficiency value.  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize separator configuration to dictionary.

## CHP

```python
CHP
```

Combined Heat and Power unit.

Converts biogas to electricity and heat with configurable efficiency.

Attributes:
    P_el_nom (float): Nominal electrical power in kW.
    eta_el (float): Electrical efficiency (0-1).
    eta_th (float): Thermal efficiency (0-1).
    ch4_content_default (float): Methane fraction assumed only when the
        supplied gas carries no composition (0-1).
    lhv_ch4 (float): Lower heating value of methane in kWh/m³.
    own_consumption_fraction (float): Share of the generated electricity
        the unit's own auxiliaries draw (0-1).
    load_factor (float): Current operating point (0-1).

Example:
    >>> chp = CHP("chp1", P_el_nom=500, eta_el=0.40, eta_th=0.45)
    >>> chp.initialize()
    >>> result = chp.step(t=0, dt=1/24, inputs={"Q_ch4": 1000})

### Methods for CHP

#### __init__

```python
__init__(self, component_id: 'str', P_el_nom: 'float' = 500.0, eta_el: 'float' = 0.4, eta_th: 'float' = 0.45, name: 'str | None' = None, ch4_content_default: 'float' = 0.6, lhv_ch4: 'float' = 10.0, own_consumption_fraction: 'float' = 0.03)
```

Initialize CHP unit.

Args:
    component_id (str): Unique identifier.
    P_el_nom (float): Nominal electrical power in kW. Defaults to 500.0.
    eta_el (float): Electrical efficiency (0-1). Defaults to 0.40.
    eta_th (float): Thermal efficiency (0-1). Defaults to 0.45.
    name (Optional[str]): Human-readable name. Defaults to component_id.
    ch4_content_default (float): Methane fraction (0-1) used only as a
        fallback when neither the storage nor the digester reports the
        composition of the supplied gas. Defaults to 0.60.
    lhv_ch4 (float): Lower heating value of methane in kWh/m³.
        Defaults to 10.0 (9.97 kWh/m³ at standard conditions).
    own_consumption_fraction (float): Share of the generated
        electricity drawn by the unit's own auxiliaries (coolant pumps,
        radiator fans, gas blower, controls), 0-1. Defaults to 0.03,
        a typical value; ``P_el`` stays the gross output.

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'CHP'
```

Create from dictionary.

Args:
    config (Dict[str, Any]): Component configuration.

Returns:
    CHP: Initialized CHP component.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize CHP state.

Args:
    initial_state (Optional[Dict[str, Any]]): Initial state with keys:  
        - 'load_factor': Initial load factor (0-1)  
        If None, uses default initialization.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

Args:
    t (float): Current time in days.
    dt (float): Time step in days.
    inputs (Dict[str, Any]): Input data with keys:  
        - 'Q_ch4': Methane flow rate [m³/d] (direct input)  
        - 'Q_gas_supplied_m3_per_day': Available biogas from storage [m³/d]  
        - 'Q_ch4_supplied_m3_per_day': Methane within that biogas [m³/d]  
        - 'CH4_fraction': Methane fraction of the supplied biogas [0-1],  
          used when 'Q_ch4_supplied_m3_per_day' is absent  
        - 'Q_gas': Total biogas of the direct digester stream [m³/d],  
          gives the methane fraction of the direct 'Q_ch4' path  
        - 'load_setpoint': Desired load factor [0-1] (optional)  

Returns:
    Dict[str, Any]: Output data with keys:  
        - 'P_el': Electrical power [kW]  
        - 'P_th': Thermal power [kW]  
        - 'Q_gas_consumed': Biogas consumption [m³/d]  
        - 'Q_gas_out_m3_per_day': Gas demand for connected storages [m³/d]  
        - 'Q_ch4_remaining': Remaining methane [m³/d]  
        - 'CH4_fraction': Methane fraction the step was computed with  
        - 'P_consumed': Electricity drawn by the unit's auxiliaries [kW]  
        - 'P_el_net': 'P_el' minus 'P_consumed' [kW]  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize to dictionary.

Returns:
    Dict[str, Any]: Component configuration as dictionary.

## GasStorage

```python
GasStorage
```

Gas storage component.

Arguments:
    component_id: unique id
    storage_type: 'membrane' | 'dome' | 'compressed'
    capacity_m3: usable gas volume at STP (m^3)
    p_min_bar: minimum operating pressure (bar)
    p_max_bar: maximum safe pressure (bar)
    name: optional human-readable name
    initial_ch4_fraction: CH4 volume fraction of the initial fill (0-1)
    initial_co2_fraction: CO2 volume fraction of the initial fill (0-1)

The stored gas is treated as ideally mixed: inflow is blended into the
inventory first, and everything leaving in the same step (supply, overflow,
safety vent) carries the blended composition. The remainder
``1 - CH4 - CO2`` is H2, water vapour and trace gases.

### Methods for GasStorage

#### __init__

```python
__init__(self, component_id: 'str', storage_type: 'str' = 'membrane', capacity_m3: 'float' = 1000.0, p_min_bar: 'float' = 0.95, p_max_bar: 'float' = 1.05, initial_fill_fraction: 'float' = 0.1, name: 'str | None' = None, initial_ch4_fraction: 'float' = 0.6, initial_co2_fraction: 'float' = 0.4)
```

Args:
    component_id: unique id
    storage_type: 'membrane' | 'dome' | 'compressed'
    capacity_m3: usable gas volume at STP (m^3)
    p_min_bar: minimum operating pressure (bar)
    p_max_bar: maximum safe pressure (bar)
    initial_fill_fraction: initial stored fraction of capacity (0-1)
    name: optional human-readable name
    initial_ch4_fraction: CH4 volume fraction of the initial fill (0-1)
    initial_co2_fraction: CO2 volume fraction of the initial fill (0-1)

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'GasStorage'
```

Create GasStorage from dict produced by to_dict.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize storage state; initial_state may contain stored_volume_m3,
pressure_setpoint_bar, ch4_fraction, co2_fraction, cumulative_vented_m3.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a snapshot taken with :meth:`get_state`.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

One simulation step.

Args:
    t:
    dt:
    inputs: Inputs dictionary may contain:  
        - 'Q_gas_in_m3_per_day'   : gas inflow from digesters/other sources (m^3/day)  
        - 'Q_ch4_in_m3_per_day'   : methane within that inflow (m^3/day) (optional)  
        - 'Q_co2_in_m3_per_day'   : CO2 within that inflow (m^3/day) (optional)  
          Inflow without a composition is taken to match the stored gas.  
        - 'Q_gas_out_m3_per_day'  : requested gas outflow (demand) (m^3/day)  
        - 'set_pressure'          : desired pressure setpoint (bar)  (optional)  
        - 'vent_to_flare'         : bool, if True allow venting to flare when overpressure (default True)  

Returns:
    object: Returns outputs_data with keys:  
        - 'stored_volume_m3'  
        - 'pressure_bar'  
        - 'utilization' (0-1)  
        - 'vented_volume_m3' (this timestep)  
        - 'Q_gas_supplied_m3_per_day' (actual supply that was delivered)  
        - 'Q_ch4_supplied_m3_per_day' (methane within that supply)  
        - 'CH4_fraction', 'CO2_fraction' (composition of the stored gas)  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize configuration + current state.

#### withdraw

```python
withdraw(self, volume_m3: 'float') -> 'float'
```

Take gas out of the storage outside of :meth:`step`.

Used by the plant for consumers whose demand is only known after the
storage was stepped (the auxiliary boiler). The supply reported for
the step is not changed.

Args:
    volume_m3 (float): Volume asked for [m³].

Returns:
    float: Volume actually taken [m³], limited to what is stored.

## Flare

```python
Flare
```

Flare component for combusting vented biogas.

The flare accepts an input `Q_gas_in_m3_per_day` and will combust it.
It reports `vented_volume_m3` for the current timestep and `cumulative_vented_m3`.

Parameters
----------
component_id : str
    Unique id for the flare component.
destruction_efficiency : float
    Fraction of methane destroyed (0..1). Default 0.98.
name : Optional[str]
    Human readable name.
ch4_fraction_default : float
    Methane fraction (0..1) assumed only when the incoming gas carries no
    ``CH4_fraction``. Default 0.6.

### Methods for Flare

#### __init__

```python
__init__(self, component_id: 'str', destruction_efficiency: 'float' = 0.98, name: 'str | None' = None, ch4_fraction_default: 'float' = 0.6)
```

Initialize a component.

Parameters
----------
component_id : str
    Unique identifier for this component
component_type : ComponentType
    Type of component
name : Optional[str]
    Human-readable name (defaults to component_id)

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'Flare'
```

Instantiate Flare from dict created by `to_dict`.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize flare internal state.

Args:
    initial_state: optional dict with 'cumulative_vented_m3' to restore state.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a snapshot taken with :meth:`get_state`.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Process one timestep and combust incoming gas.

Args:
    t: current simulation time [days]
    dt: timestep length [days]
    inputs: dictionary that may contain:  
        - 'Q_gas_in_m3_per_day': inflow (m³/day)  
        - 'CH4_fraction': methane fraction in the gas (0..1). Defaults to  
          ``ch4_fraction_default`` when the source reports none.

Returns:
    outputs_data dict with keys:  
        - 'vented_volume_m3' (this timestep)  
        - 'cumulative_vented_m3'  
        - 'CH4_destroyed_m3' (m³ of CH4 destroyed this step)  
        - 'CH4_slip_m3' (m³ of CH4 passing the flame unburnt this step)  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize flare configuration and state.

## HeatingSystem

```python
HeatingSystem
```

Heating system for maintaining digester temperature.

Calculates heat demand and energy consumption based on temperature
difference and available waste heat from CHP.

Attributes:
    target_temperature: Target digester temperature in K.
    heat_loss_coefficient: Heat loss coefficient (UA) in kW/K, or ``None``
        to take it from a connected digester that defines k-values
        (falling back to 0.5 kW/K).
    feedstock: Feedstock used to derive per-substrate density and c_p
        for the sensible-heat term. Optional — when omitted, only
        the UAΔT loss term contributes to demand.

Example:
    >>> heating = HeatingSystem("heat1", target_temperature=315.15, heat_loss_coefficient=0.5)
    >>> heating.initialize()
    >>> result = heating.step(t=0, dt=1/24, inputs={"T_digester": 315.15, "P_th_available": 200})

### Methods for HeatingSystem

#### __init__

```python
__init__(self, component_id: 'str', target_temperature: 'float' = 315.15, heat_loss_coefficient: 'float | None' = None, name: 'str | None' = None, feedstock=None)
```

Initialize heating system.

Args:
    component_id: Unique identifier.
    target_temperature: Target digester temperature in K. Defaults to 315.15
        (42 °C), matching the default of :class:`Digester`.
    heat_loss_coefficient: Heat loss coefficient (UA) in kW/K. An explicit
        value always wins. When ``None`` (default), the coefficient a
        connected digester derives from its k-values and geometry is
        used, and 0.5 kW/K when there is none.
    name: Human-readable name. Defaults to component_id.
    feedstock: Optional :class:`Feedstock` for sensible-heat calculation.

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'HeatingSystem'
```

Create from dictionary.

Args:
    config: Component configuration.

Returns:
    Initialized heating system component.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize heating system state.

Args:
    initial_state: Optional state to restore; ``energy_consumed``
        (cumulative auxiliary energy in kWh) is carried over.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

Args:
    t: Current time in days.
    dt: Time step in days.
    inputs: Input data with keys:  
        - 'T_digester': Current digester temperature [K]  
        - 'T_ambient': Ambient temperature [K] (heat losses only)  
        - 'T_ground': Soil temperature [K]; applies to the floor-slab  
          share of a digester-derived heat loss coefficient  
        - 'heat_loss_coefficient_ground': that floor-slab share [kW/K]  
        - 'T_substrate': Substrate inlet temperature [K]; overrides the  
          per-substrate ``Temp`` of the feedstock  
        - 'heat_loss_coefficient': UA of the connected digester [kW/K],  
          used when this heating system has none of its own  
        - 'P_th_available': Available thermal power from CHP [kW]  
        - 'Q_substrates': Substrate feed rates [m³/d]  
          ('Q_substrates_fed' from a connected digester is accepted too)

Returns:
    Output data with keys:  
        - 'Q_heat_supplied': Heat supplied [kW]  
        - 'P_th_used': Thermal power used from CHP [kW]  
        - 'P_aux_heat': Auxiliary heating needed [kW]  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize to dictionary.

Returns:
    Component configuration as dictionary.

## Boiler

```python
Boiler
```

Auxiliary gas boiler for backup and peak heating.

Covers the residual heat demand (``P_aux_heat`` from :class:`HeatingSystem`)
that CHP waste heat cannot supply.  Supports biogas-only, natural-gas-only,
or dual-fuel operation.

Attributes:
    P_th_nom (float):    Nominal thermal output [kW].
    efficiency (float):  Rated thermal efficiency at full load (0-1).
    fuel_type (str):     Fuel mode: ``"biogas"`` | ``"natural_gas"`` | ``"dual"``.
    lhv_biogas (float):  Lower heating value of biogas [kWh/m3].
    lhv_natural_gas (float): LHV of natural gas [kWh/m3].

Example:
    >>> boiler = Boiler("boiler_1", P_th_nom=200.0, fuel_type="dual",
    ...                 efficiency=0.92)
    >>> boiler.initialize()
    >>> out = boiler.step(t=0, dt=1/24,
    ...     inputs={"P_th_demand": 80.0,
    ...             "Q_gas_available_m3_per_day": 50.0})

### Methods for Boiler

#### __init__

```python
__init__(self, component_id: 'str', P_th_nom: 'float' = 200.0, efficiency: 'float' = 0.9, fuel_type: 'str' = 'dual', lhv_biogas: 'float' = 6.0, lhv_natural_gas: 'float' = 10.0, name: 'str | None' = None, lhv_ch4: 'float' = 10.0)
```

Initialize boiler.

Args:
    component_id:    Unique identifier.
    P_th_nom:        Nominal thermal power [kW].  Default 200.
    efficiency:      Rated full-load thermal efficiency (0-1).  Default 0.90.
    fuel_type:       Fuel mode — ``"biogas"``, ``"natural_gas"``,
                     or ``"dual"`` (biogas first, then natural gas).
                     Default ``"dual"``.
    lhv_biogas:      Lower heating value of biogas [kWh/m3].
                     Default 6.0 (KTBL 2013 at 60% CH4). Used only
                     when the gas supply reports no ``CH4_fraction``.
    lhv_natural_gas: Lower heating value of natural gas [kWh/m3].
                     Default 10.0 (DVGW G 260 H-gas).
    name:            Human-readable display name.
    lhv_ch4:         Lower heating value of methane [kWh/m3]. With a
                     ``CH4_fraction`` input the biogas heating value
                     is ``lhv_ch4 * CH4_fraction``. Default 10.0.

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'Boiler'
```

Create Boiler from dictionary (produced by :meth:`to_dict`).

Args:
    config: Configuration dictionary.

Returns:
    Initialized Boiler instance.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize boiler state.

Args:
    initial_state: Optional dict with keys:  
        - ``energy_supplied``:    cumulative heat output [kWh]  
        - ``gas_consumed_total``: cumulative biogas consumed [m3]  
        - ``ng_consumed_total``:  cumulative natural gas consumed [m3]  
        - ``operating_hours``:    cumulative run time [h]  

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

The boiler fires to satisfy ``P_th_demand`` up to its nominal
capacity.  Gas is drawn first from available biogas (if provided),
then from the natural gas grid if the fuel mode allows it.

Args:
    t:  Current simulation time [days].
    dt: Time step [days].
    inputs: Dict with optional keys:  
        - ``P_th_demand`` [kW]:  
            Heat demand to be covered.  Accepts ``P_aux_heat``
            (the key emitted by :class:`HeatingSystem`) as alias.  
        - ``Q_gas_available_m3_per_day`` [m3/d]:  
            Biogas available from gas storage.  Only relevant for
            ``fuel_type`` ``"biogas"`` or ``"dual"``.  
        - ``enable`` [bool]:  
            If *False*, boiler is forced off.  Default *True*.

Returns:
    Dict with keys:  
        - ``P_th_supplied`` [kW]:  
            Actual thermal output delivered.  
        - ``P_th_available`` [kW]:  
            Alias for ``P_th_supplied`` (for HeatingSystem input).  
        - ``Q_gas_consumed_m3_per_day`` [m3/d]:  
            Biogas consumption rate.  
        - ``Q_natural_gas_m3_per_day`` [m3/d]:  
            Natural gas consumption rate.  
        - ``is_running`` [bool]:  
            Whether the boiler is currently firing.  
        - ``load_fraction`` [float]:  
            Current output as fraction of nominal (0-1).  
        - ``efficiency_actual`` [float]:  
            Effective efficiency at this load point.  
        - ``P_th_unmet`` [kW]:  
            Demand the boiler could not cover (above nominal output
            or above the available biogas).

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize configuration and cumulative state to dictionary.

## BiogasUpgrading

```python
BiogasUpgrading
```

Biogas upgrading unit for grid-quality biomethane production.

Receives raw biogas from gas storages, upgrades it to biomethane, and
passes capacity overflow to a downstream Flare via the ``gas`` connection.

Parameters
----------
component_id : str
    Unique identifier.
capacity_m3h : float
    Maximum raw biogas throughput [m³/h]. Default 500.
ch4_recovery : float
    Fraction of incoming CH4 recovered as biomethane [0..1]. Default 0.98.
ch4_content_in : float
    Expected CH4 fraction in raw biogas [0..1]. Default 0.55.
    Overridden per-step by the ``CH4_fraction`` input key if provided.
ch4_content_out : float
    Required CH4 fraction in biomethane product (grid spec) [0..1]. Default 0.97.
name : str, optional
    Human-readable display name.
specific_electricity : float
    Electricity demand per m³ of raw biogas treated [kWh/m³]. Default 0.25,
    a mid value: pressure swing adsorption, water scrubbing and membrane
    units lie around 0.2-0.3, amine scrubbing near 0.1 (plus process heat).

### Methods for BiogasUpgrading

#### __init__

```python
__init__(self, component_id: 'str', capacity_m3h: 'float' = 500.0, ch4_recovery: 'float' = 0.98, ch4_content_in: 'float' = 0.55, ch4_content_out: 'float' = 0.97, name: 'str | None' = None, specific_electricity: 'float' = 0.25)
```

Initialize a component.

Parameters
----------
component_id : str
    Unique identifier for this component
component_type : ComponentType
    Type of component
name : Optional[str]
    Human-readable name (defaults to component_id)

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'BiogasUpgrading'
```

Reconstruct from dict produced by to_dict.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize or restore cumulative state.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a snapshot taken with :meth:`get_state`.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Process one simulation timestep.

Args:
    t:   current simulation time [days]
    dt:  timestep length [days]
    inputs: may contain:
        ``Q_gas_in_m3_per_day``  — raw biogas inflow [m³/day]
        ``CH4_fraction``         — actual CH4 fraction (overrides ch4_content_in)

Returns:
    outputs_data with keys:
        ``Q_biomethane_m3_per_day``   — biomethane to grid [m³/day]
        ``Q_offgas_m3_per_day``       — CO2-rich reject gas [m³/day]
        ``Q_gas_out_m3_per_day``      — capacity overflow to paired flare [m³/day]
        ``utilization``               — fraction of capacity used [0..1]
        ``cumulative_gas_in_m3``
        ``cumulative_biomethane_m3``
        ``cumulative_offgas_m3``
        ``cumulative_overflow_m3``

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize configuration and cumulative state.

## Pump

```python
Pump
```

Pump component for material handling in biogas plants.

Models different pump types for substrate feeding, recirculation, and
digestate transfer. Calculates power consumption based on flow rate,
pressure head, and pump efficiency.

Attributes:
    pump_type: Type of pump (centrifugal, progressive_cavity, piston)
    Q_nom: Nominal flow rate [m³/d]
    pressure_head: Pressure head [m] or [bar]
    efficiency: Pump efficiency at nominal point (0-1)
    motor_efficiency: Motor efficiency (0-1)
    fluid_density: Fluid density [kg/m³]
    speed_control: Enable variable speed drive (VSD)
    current_flow: Current flow rate [m³/d]
    is_running: Pump operating state

Example:
    >>> pump = Pump(
    ...     "feed_pump",
    ...     pump_type="progressive_cavity",
    ...     Q_nom=10.0,
    ...     pressure_head=50.0
    ... )
    >>> pump.initialize()
    >>> result = pump.step(0, 1/24, {'Q_setpoint': 8.0})

### Methods for Pump

#### __init__

```python
__init__(self, component_id: 'str', pump_type: 'str' = 'progressive_cavity', Q_nom: 'float' = 10.0, pressure_head: 'float' = 50.0, efficiency: 'float | None' = None, motor_efficiency: 'float' = 0.9, fluid_density: 'float' = 1020.0, speed_control: 'bool' = True, name: 'str | None' = None)
```

Initialize pump component.

Args:
    component_id: Unique identifier
    pump_type: Type of pump ("centrifugal", "progressive_cavity", "piston")
    Q_nom: Nominal flow rate [m³/d]
    pressure_head: Design pressure head [m]
    efficiency: Pump efficiency (0-1), calculated if None
    motor_efficiency: Motor efficiency (0-1)
    fluid_density: Fluid density [kg/m³]
    speed_control: Enable variable speed drive
    name: Human-readable name

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'Pump'
```

Create pump from dictionary.

Args:
    config: Configuration dictionary

Returns:
    Pump instance

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize pump state.

Args:
    initial_state: Optional initial state dictionary with keys:  
        - 'is_running': Initial pump state  
        - 'current_flow': Initial flow rate [m³/d]  
        - 'operating_hours': Cumulative operating hours  
        - 'energy_consumed': Cumulative energy [kWh]  
        - 'total_volume_pumped': Cumulative volume [m³]  

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

Args:
    t: Current time [days]
    dt: Time step [days]
    inputs: Input data with optional keys:  
        - 'Q_setpoint': Desired flow rate [m³/d]  
        - 'Q_actual': Actual flow from connected upstream component [m³/d].  
          If provided, overrides setpoint-based calculation and is used
          directly for power consumption.  
        - 'Q_out': Actual effluent flow from an upstream digester [m³/d].  
        - 'Q_in': Flow handed over by the plant on a liquid connection [m³/d].  
        - 'state_in': ADM1 state of that stream; passed on as 'state_out'.  
          Used when the pump is connected between digesters.  
        - 'enable_pump': Enable/disable pump  
        - 'fluid_density': Fluid density [kg/m³]  
        - 'fluid_viscosity': Fluid viscosity [Pa·s]  
        - 'pressure_head': Required pressure head [m]  

Returns:
    Dict with keys:  
        - 'P_consumed': Power consumption [kW]  
        - 'Q_actual': Actual flow rate [m³/d]  
        - 'is_running': Current running state  
        - 'efficiency': Current operating efficiency  
        - 'pressure_actual': Actual pressure head [m]  
        - 'speed_fraction': Speed as fraction of nominal  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize pump to dictionary.

Returns:
    Dictionary representation

## Mixer

```python
Mixer
```

Mixer/agitator component for biogas digesters.
Models mechanical or hydraulic mixing systems that maintain homogeneity
in anaerobic digesters. Calculates power consumption based on mixer type,
operating conditions, and fluid properties.

Attributes:
    mixer_type: Type of mixer (propeller, paddle, jet)
    tank_volume: Tank volume [m³]
    tank_diameter: Tank diameter [m]
    tank_height: Tank height [m]
    mixing_intensity: Mixing intensity level
    power_installed: Installed mixer power [kW]
    impeller_diameter: Impeller diameter [m]
    operating_speed: Mixer rotational speed [rpm]
    intermittent: Intermittent operation mode
    on_time_fraction: Fraction of time mixer is on (0-1)

Example:
    >>> mixer = Mixer(
    ...     "mix1",
    ...     mixer_type="propeller",
    ...     tank_volume=2000,
    ...     mixing_intensity="medium"
    ... )
    >>> mixer.initialize()
    >>> result = mixer.step(0, 1/24, {})

### Methods for Mixer

#### __init__

```python
__init__(self, component_id: 'str', mixer_type: 'str' = 'propeller', tank_volume: 'float' = 2000.0, tank_diameter: 'float | None' = None, tank_height: 'float | None' = None, mixing_intensity: 'str' = 'medium', power_installed: 'float | None' = None, impeller_diameter: 'float | None' = None, operating_speed: 'float | None' = None, intermittent: 'bool' = True, on_time_fraction: 'float' = 0.25, name: 'str | None' = None, fluid_density: 'float' = 1020.0, fluid_viscosity: 'float' = 0.05, ts_reference: 'float' = 6.0, viscosity_ts_coefficient: 'float' = 0.5)
```

Initialize mixer component.

Args:
    component_id: Unique identifier
    mixer_type: Type of mixer ("propeller", "paddle", "jet")
    tank_volume: Tank liquid volume [m³]
    tank_diameter: Tank diameter [m] (calculated if None)
    tank_height: Tank height [m] (calculated if None)
    mixing_intensity: Intensity level ("low", "medium", "high")
    power_installed: Installed power [kW] (calculated if None)
    impeller_diameter: Impeller diameter [m] (calculated if None)
    operating_speed: Rotational speed [rpm] (calculated if None)
    intermittent: Enable intermittent operation
    on_time_fraction: Fraction of time mixer is on (0-1)
    name: Human-readable name
    fluid_density: Fluid density [kg/m³]
    fluid_viscosity: Apparent viscosity [Pa·s] at the reference state
        (35 °C, ``ts_reference``). 0.050 is typical for biogas substrate.
    ts_reference: Total solids [% FM] at which ``fluid_viscosity`` holds.
    viscosity_ts_coefficient: Exponential TS sensitivity ``b`` [1/% TS]
        in ``μ ∝ exp(b · (TS − ts_reference))``; 0 switches the TS
        coupling off. The default 0.5 (about a factor 10 per 4.6 % TS)
        is an order-of-magnitude value for digestate, not a fitted
        one. TODO: source needs verification; calibrate per plant.

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'Mixer'
```

Create mixer from dictionary.

Args:
    config: Configuration dictionary

Returns:
    Mixer instance

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize mixer state.

Args:
    initial_state: Optional initial state dictionary with keys:  
        - 'is_running': Mixer running state  
        - 'current_speed_fraction': Speed fraction (0-1)  
        - 'operating_hours': Cumulative operating hours  
        - 'energy_consumed': Cumulative energy [kWh]  

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

Args:
    t: Current time [days]
    dt: Time step [days]
    inputs: Input data with optional keys:  
        - 'speed_setpoint': Desired speed fraction (0-1)  
        - 'enable_mixing': Enable/disable mixer  
        - 'fluid_viscosity': Fluid viscosity [Pa·s]; overrides the  
          temperature / TS model for this step  
        - 'temperature' or 'T_digester': Fluid temperature [K]  
        - 'TS': Total solids of the tank content [% FM], as reported by  
          a connected digester

Returns:
    Dict with keys:  
        - 'P_consumed': Power consumption, mean over this step [kW]  
        - 'P_running': Power while the mixer runs [kW]  
        - 'P_average': Long-run average power [kW]  
        - 'is_running': True when the mixer ran during this step  
        - 'mixing_quality': Mixing quality index (0-1)  
        - 'reynolds_number': Reynolds number  
        - 'power_number': Power number  
        - 'mixing_time': Mixing time [min]  
        - 'shear_rate': Average shear rate [1/s]  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize mixer to dictionary.

Returns:
    Dictionary representation

## SubstrateStorage

```python
SubstrateStorage
```

Storage facility component for biogas plant substrates.

Models storage of different substrate types with inventory tracking,
quality degradation, and capacity management. Supports both solid
(silage, solid manure) and liquid (liquid manure, slurry) substrates.

Attributes:
    storage_type: Type of storage facility
    substrate_type: Category of substrate stored
    capacity: Maximum storage capacity [t or m³]
    current_level: Current inventory level [t or m³]
    quality_factor: Current quality relative to fresh (0-1)
    degradation_rate: Quality degradation rate [1/d]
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

### Methods for SubstrateStorage

#### __init__

```python
__init__(self, component_id: 'str', storage_type: 'str' = 'vertical_silo', substrate_type: 'str' = 'corn_silage', capacity: 'float' = 1000.0, initial_level: 'float | None' = None, degradation_rate: 'float | None' = None, temperature: 'float' = 288.15, name: 'str | None' = None, density: 'float | None' = None, dry_matter: 'float | None' = None, vs_content: 'float | None' = None)
```

Initialize substrate storage component.

Args:
    component_id: Unique identifier
    storage_type: Type of storage ("vertical_silo", "tank", etc.)
    substrate_type: Substrate category ("corn_silage", "manure_liquid", etc.)
    capacity: Maximum capacity [t or m³]
    initial_level: Initial inventory [t or m³]. ``None`` (default)
        makes the stock unlimited: the storage always delivers what is
        asked, tracks no level, needs no refills and loses nothing to
        degradation. Use it for long runs where the inventory is not
        of interest. Pass a number (``0.0`` for an empty storage) to
        track the stock.
    degradation_rate: Quality degradation rate [1/d] (auto-calculated if None)
    temperature: Storage temperature [K]
    name: Human-readable name

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'SubstrateStorage'
```

Create storage from dictionary.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize storage state.

Args:
    initial_state: Optional initial state with keys:  
        - 'current_level': Inventory level [t or m³]  
        - 'quality_factor': Quality factor (0-1)  
        - 'storage_time': Time stored [days]  
        - 'cumulative_losses': Total losses [t or m³]  

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

Args:
    t: Current time [days]
    dt: Time step [days]
    inputs: Input data with optional keys:  
        - 'withdrawal_rate': Withdrawal rate [t/d or m³/d]  
        - 'refill_amount': Amount to add [t or m³]  
        - 'refill_quality': Quality of refill (0-1)  
        - 'temperature': Ambient/storage temperature [K]  

Returns:
    Dict with keys:  
        - 'current_level': Current inventory [t or m³]  
        - 'utilization': Fill level (0-1)  
        - 'quality_factor': Current quality (0-1)  
        - 'available_mass': Usable inventory [t or m³]  
        - 'degradation_rate': Current degradation rate [1/d]  
        - 'losses_this_step': Mass lost this timestep [t or m³]  
        - 'withdrawn_this_step': Mass withdrawn [t or m³]  
        - 'is_empty': Storage empty flag  
        - 'is_full': Storage full flag  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize storage to dictionary.

#### withdraw

```python
withdraw(self, amount: 'float') -> 'float'
```

Take substrate out of the storage between steps.

A feeder decides how much it draws only after it has seen the stock, so
the plant steps the storage first (losses, refill) and books the
feeder's actual withdrawal here, without running the step twice.

Args:
    amount: Requested amount [same unit as ``capacity``, tonnes FM in a plant].

Returns:
    Amount actually withdrawn, limited by the stock.

## Feeder

```python
Feeder
```

Feeder component for automated substrate dosing.

Models feeding systems that transfer substrates from storage to digesters.
Includes realistic operational characteristics like dosing accuracy,
capacity limits, and power consumption.

Attributes:
    feeder_type: Type of feeding system
    Q_max: Maximum flow rate [m³/d or t/d]
    substrate_type: Physical category of substrate
    dosing_accuracy: Accuracy of flow control (std dev as fraction)
    power_installed: Installed motor power [kW]
    current_flow: Current actual flow rate [m³/d or t/d]
    is_running: Operating state

Example:
    >>> feeder = Feeder(
    ...     "feed1",
    ...     feeder_type="screw",
    ...     Q_max=20,
    ...     substrate_type="solid"
    ... )
    >>> feeder.initialize()
    >>> result = feeder.step(0, 1/24, {'Q_setpoint': 15})

### Methods for Feeder

#### __init__

```python
__init__(self, component_id: 'str', feeder_type: 'str | None' = None, Q_max: 'float' = 20.0, substrate_type: 'str | None' = None, dosing_accuracy: 'float | None' = None, power_installed: 'float | None' = None, enable_dosing_noise: 'bool' = True, name: 'str | None' = None, Q_setpoint: 'float | None' = None, substrate_index: 'int | None' = None, flow_to_mass_factor: 'float' = 1.0, specific_energy: 'float | None' = None, seed: 'int | None' = None)
```

Initialize feeder component.

Args:
    component_id: Unique identifier
    feeder_type: Type of feeder ("screw", "progressive_cavity", etc.)
    Q_max: Maximum flow rate [m³/d or t/d]
    substrate_type: Substrate category ("solid", "slurry", "liquid", "fibrous")
    dosing_accuracy: Standard deviation of flow as fraction (auto if None)
    power_installed: Installed power [kW] (auto-calculated if None)
    enable_dosing_noise: Add realistic dosing variance
    name: Human-readable name
    Q_setpoint: Standing flow setpoint, in the unit of the digester's
        ``Q_substrates``. Used whenever the step inputs carry no
        ``Q_setpoint``; ``None`` leaves the feeder idle until one arrives.
    substrate_index: Slot of the digester's ``Q_substrates`` this
        feeder delivers into. Required to feed a digester in a plant.
    flow_to_mass_factor: Tonnes of fresh matter per unit of flow
        [t per flow unit]. 1.0 when the flow is in t/d (the default
        ``Feedstock`` convention); ``density / 1000`` when it is in m³/d.
        Converts the flow for the storage balance and for
        ``specific_energy``.
    specific_energy: Electricity demand per tonne fed [kWh/t FM]. When
        set it replaces the load-curve estimate from
        ``power_installed``; a blockage still multiplies it by 1.5.
    seed: Seed of the feeder's own random generator (dosing noise,
        blockages). ``None`` derives it from ``component_id``, so
        every feeder has its own stream and repeated runs give the
        same results.

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'Feeder'
```

Create feeder from dictionary.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Initialize feeder state.

Args:
    initial_state: Optional initial state with keys:  
        - 'is_running': Initial operating state  
        - 'current_flow': Initial flow rate [m³/d or t/d]  
        - 'operating_hours': Cumulative operating hours  
        - 'energy_consumed': Cumulative energy [kWh]  
        - 'total_mass_fed': Cumulative mass [t or m³]  
        - 'n_starts', 'n_blockages': Event counters  

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Perform one simulation time step.

Args:
    t: Current time [days]
    dt: Time step [days]
    inputs: Input data with optional keys:  
        - 'Q_setpoint': Desired flow rate [m³/d or t/d]; falls back to  
          the ``Q_setpoint`` given to the constructor  
        - 'enable_feeding': Enable/disable feeder  
        - 'substrate_available': Amount available in storage [t or m³]  
        - 'speed_setpoint': Desired speed fraction (0-1)  

Returns:
    Dict with keys:  
        - 'Q_actual': Actual flow rate [m³/d or t/d]  
        - 'is_running': Current operating state  
        - 'load_factor': Operating load (0-1)  
        - 'P_consumed': Power consumption [kW]  
        - 'blockage_detected': Blockage alarm  
        - 'dosing_error': Deviation from setpoint [%]  
        - 'speed_fraction': Current speed fraction  

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize feeder to dictionary.

## PhysicalSensor

```python
PhysicalSensor
```

Generic physical sensor with realistic measurement behavior.

For ``sensor_type="pH"`` an optional Nernst temperature compensation can
be enabled by supplying *temperature_signal_key*.  Without it the sensor
behaves as if the process temperature always equals the calibration
reference (no systematic temperature error).

The Nernst correction models what an un-compensated pH electrode reads at
the actual process temperature::

    pH_apparent = pH_iso + (pH_true − pH_iso) × (T_ref / T_actual)

This systematic shift is applied after the response lag and before the
noise / calibration errors, because it is a physical electrode property,
not measurement uncertainty.

Args:
    component_id: Unique component identifier.
    sensor_type: One of ``pH``, ``temperature``, ``pressure``, ``level``,
        or ``flow``.
    signal_key: Input key to read from connected upstream outputs. If
        omitted a type-specific default is used.
    measurement_range: Inclusive valid measurement range.
    measurement_noise: Gaussian noise standard deviation in engineering
        units.
    accuracy: Maximum fixed calibration offset in engineering units.
    drift_rate: Linear drift rate in engineering units per day.
    response_time: First-order lag time constant in days.
    sample_interval: Sampling interval in days. The output is held between
        samples.
    unit: Engineering unit label.
    output_key: Namespaced output key for the measured value.
    rng_seed: Optional random seed for deterministic runs.
    name: Human-readable component name.
    temperature_signal_key: Input key that provides the process temperature
        in Kelvin.  Only used when ``sensor_type="pH"``.  When ``None``
        (default) no Nernst correction is applied.
    temperature_reference: Electrode calibration temperature in Kelvin.
        Defaults to 298.15 K (25 °C).
    pH_isopotential: pH at which the electrode gives the same reading
        regardless of temperature.  Defaults to 7.0.

### Methods for PhysicalSensor

#### __init__

```python
__init__(self, component_id: 'str', sensor_type: 'str' = 'temperature', signal_key: 'str | None' = None, measurement_range: 'tuple[float, float] | None' = None, measurement_noise: 'float' = 0.0, accuracy: 'float' = 0.0, drift_rate: 'float' = 0.0, response_time: 'float' = 0.0, sample_interval: 'float' = 0.0, unit: 'str | None' = None, output_key: 'str | None' = None, rng_seed: 'int | None' = None, name: 'str | None' = None, temperature_signal_key: 'str | None' = None, temperature_reference: 'float' = 298.15, pH_isopotential: 'float' = 7.0)
```

Initialize a component.

Parameters
----------
component_id : str
    Unique identifier for this component
component_type : ComponentType
    Type of component
name : Optional[str]
    Human-readable name (defaults to component_id)

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'PhysicalSensor'
```

Create sensor from serialized configuration.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Reset common sensor state, restore from *initial_state*, run subclass hook.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Advance the sensor by one simulation step.

Reads the configured signal from upstream outputs, then applies
response lag, Nernst temperature correction (pH only), calibration
error, drift, noise, and range limits.

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize sensor configuration and state.

## ChemicalSensor

```python
ChemicalSensor
```

Generic chemical analyzer with sampling delay and drift.

When *measurement_noise*, *measurement_delay*, or *detection_limit* are
omitted, they are taken from ``_ANALYZER_METHOD_DEFAULTS`` for the chosen
*analyzer_method*, so different analyzer types produce different
measurement fidelity and timing out of the box.

Args:
    component_id: Unique component identifier.
    sensor_type: One of ``VFA``, ``ammonia``, ``COD``, or ``nutrients``.
    analyzer_method: Measurement principle such as titration or spectroscopy.
    signal_key: Input key to read from upstream outputs. If omitted,
        a type-specific default is used.
    measurement_range: Inclusive valid measurement range.
    measurement_noise: Gaussian noise standard deviation in engineering units.
        ``None`` uses the analyzer-method default.
    accuracy: Maximum fixed calibration offset in engineering units.
    drift_rate: Linear drift rate in engineering units per day.
    sample_interval: Sampling interval in days.
    measurement_delay: Delay between sampling and reported result in days.
        ``None`` uses the analyzer-method default.
    response_time: First-order lag time constant in days applied to the
        analytical result as it settles to its final reading (e.g. ISE
        electrode equilibration). Applied every step toward the latest
        matured result, independently of the sample queue.
        ``None`` uses the analyzer-method default.
    detection_limit: Values below this threshold are reported as zero.
        ``None`` uses the analyzer-method default.
    unit: Engineering unit label.
    output_key: Namespaced output key for the measured value.
    rng_seed: Optional random seed for deterministic runs.
    name: Human-readable component name.

### Methods for ChemicalSensor

#### __init__

```python
__init__(self, component_id: 'str', sensor_type: 'str' = 'VFA', analyzer_method: 'str | None' = None, signal_key: 'str | None' = None, measurement_range: 'tuple[float, float] | None' = None, measurement_noise: 'float | None' = None, accuracy: 'float' = 0.0, drift_rate: 'float' = 0.0, sample_interval: 'float' = 0.0, measurement_delay: 'float | None' = None, response_time: 'float | None' = None, detection_limit: 'float | None' = None, unit: 'str | None' = None, output_key: 'str | None' = None, rng_seed: 'int | None' = None, name: 'str | None' = None)
```

Initialize a component.

Parameters
----------
component_id : str
    Unique identifier for this component
component_type : ComponentType
    Type of component
name : Optional[str]
    Human-readable name (defaults to component_id)

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'ChemicalSensor'
```

Create analyzer from serialized configuration.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Reset common sensor state, restore from *initial_state*, run subclass hook.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Advance the analyzer by one simulation step.

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize analyzer configuration and state.

## GasSensor

```python
GasSensor
```

Generic gas composition sensor with detection limit and response lag.

Supports two operating modes selected automatically by *measurement_delay*:

**Continuous mode** (``measurement_delay = 0``, default for NDIR,
electrochemical, paramagnetic, PID): the response lag is applied to the
live input signal every step, matching how analog gas analyzers smooth
their output.

**Batch mode** (``measurement_delay > 0``, e.g. gas chromatographs):
a sample is queued at each sampling interval and released after the
analysis delay elapses.  The response lag is then applied continuously
toward the latest released result, modelling the instrument output settling.

When *measurement_noise*, *response_time*, *measurement_delay*, or
*detection_limit* are omitted, they are taken from
``_ANALYZER_METHOD_DEFAULTS`` for the chosen *analyzer_method*.

Args:
    component_id: Unique component identifier.
    sensor_type: One of ``CH4``, ``CO2``, ``H2S``, ``O2``, or ``trace_gas``.
    analyzer_method: Measurement principle — ``infrared``, ``calorimetric``,
        ``electrochemical``, ``paramagnetic``, ``photoionization``, or
        ``gas_chromatography``.
    signal_key: Input key to read from upstream outputs.
    measurement_range: Inclusive valid measurement range.
    measurement_noise: Gaussian noise std dev in engineering units.
        ``None`` uses the analyzer-method default.
    accuracy: Maximum fixed calibration offset in engineering units.
    drift_rate: Linear drift rate in engineering units per day.
    response_time: First-order lag time constant in days.
        ``None`` uses the analyzer-method default.
    sample_interval: Sampling interval in days.
    measurement_delay: Delay from sampling to result release in days.
        ``None`` uses the analyzer-method default.  Values > 0 activate
        batch mode.
    detection_limit: Values below this threshold are reported as zero.
        ``None`` uses the analyzer-method default.
    cross_sensitivity: Mapping from input signal key to interference
        coefficient (same engineering units as the sensor output per unit
        of the interfering gas).  The total additive bias is
        ``sum(coeff * inputs[key] for key, coeff in cross_sensitivity.items())``.
        Applied after response lag and before calibration errors.
        Example — CO2 interference on a CH4 NDIR channel:
        ``{"CO2": -0.003}`` (−0.3 % CH4 per 1 % CO2).
    unit: Engineering unit label.
    output_key: Namespaced output key for the measured value.
    rng_seed: Optional random seed for deterministic runs.
    name: Human-readable component name.

### Methods for GasSensor

#### __init__

```python
__init__(self, component_id: 'str', sensor_type: 'str' = 'CH4', analyzer_method: 'str | None' = None, signal_key: 'str | None' = None, measurement_range: 'tuple[float, float] | None' = None, measurement_noise: 'float | None' = None, accuracy: 'float' = 0.0, drift_rate: 'float' = 0.0, response_time: 'float | None' = None, sample_interval: 'float' = 0.0, measurement_delay: 'float | None' = None, detection_limit: 'float | None' = None, cross_sensitivity: 'dict[str, float] | None' = None, unit: 'str | None' = None, output_key: 'str | None' = None, rng_seed: 'int | None' = None, name: 'str | None' = None)
```

Initialize a component.

Parameters
----------
component_id : str
    Unique identifier for this component
component_type : ComponentType
    Type of component
name : Optional[str]
    Human-readable name (defaults to component_id)

#### add_input

```python
add_input(self, component_id: 'str') -> 'None'
```

Add an input connection.

#### add_output

```python
add_output(self, component_id: 'str') -> 'None'
```

Add an output connection.

#### from_dict

```python
from_dict(config: 'dict[str, Any]') -> 'GasSensor'
```

Create sensor from serialized configuration.

#### get_state

```python
get_state(self) -> 'dict[str, Any]'
```

Get current component state as an independent snapshot.

The copy is deep on purpose: ``state`` holds references to the live
containers a component integrates in place (``adm1_state`` above all),
so a shallow copy would keep mutating with the component and be
worthless as a snapshot.

#### initialize

```python
initialize(self, initial_state: 'dict[str, Any] | None' = None) -> 'None'
```

Reset common sensor state, restore from *initial_state*, run subclass hook.

#### set_state

```python
set_state(self, state: 'dict[str, Any]') -> 'None'
```

Restore a state previously taken with :meth:`get_state`.

``state`` is a report of the attributes a component computes from, so
assigning the dict alone would leave the component running on its old
values -- restoring ``adm1_state`` has to reach ``self.adm1_state``,
not just ``self.state["adm1_state"]``. Every key that names an
existing writable attribute is therefore mirrored back onto it.

#### step

```python
step(self, t: 'float', dt: 'float', inputs: 'dict[str, Any]') -> 'dict[str, Any]'
```

Advance the sensor by one simulation step.

In **continuous mode** (``measurement_delay = 0``) the response lag is
applied to the live input signal before adding errors, matching the
analog behaviour of NDIR and electrochemical sensors.

In **batch mode** (``measurement_delay > 0``) a sample is queued and
released after the analysis delay, then the response lag tracks the
released result, matching the discrete output of a GC analyzer.

#### to_dict

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialize sensor configuration and state.

## Simulator

```python
Simulator
```

Single-plant ADM1 simulation driver.

Attributes
----------
adm1 : ADM1
    The model instance being driven.
solver : ODESolver
    ODE solver wrapper (default BDF, rtol=1e-6, atol=1e-8).

### Methods for Simulator

#### __init__

```python
__init__(self, adm1: 'ADM1', solver: 'ODESolver' = None) -> 'None'
```

Initialize self.  See help(type(self)) for accurate signature.

#### simulate_AD_plant

```python
simulate_AD_plant(self, tstep: 'list[float]', state_zero: 'list[float]') -> 'list[float]'
```

Integrate the ADM1 ODE for the requested time span.

Parameters
----------
tstep : [t_start, t_end]
    Time span [days].
state_zero : list of float
    Initial state vector (41 elements).

Returns
-------
list of float
    Final state vector after integration.

#### simulate_gas_production

```python
simulate_gas_production(self, tstep: 'list[float]', state_zero: 'list[float]', Q: 'list[float]') -> 'tuple[float, float]'
```

Integrate the ODE and return final-state gas production rates.

Parameters
----------
tstep : [t_start, t_end]
    Time span [days].
state_zero : list of float
    Initial state vector (41 elements).
Q : list of float
    Substrate feed rates [m³/d].

Returns
-------
(q_gas, q_ch4) : tuple of float
    Total biogas flow and methane flow [Nm³/d].

## ParallelSimulator

```python
ParallelSimulator
```

Parallel simulator for running multiple ADM1 scenarios concurrently.

### Methods for ParallelSimulator

#### __init__

```python
__init__(self, adm1: 'ADM1', n_workers: 'int | None' = None, verbose: 'bool' = True)
```

Parameters
----------
adm1 : ADM1
    Base model instance — its V_liq, V_gas, T_ad and feedstock
    substrate IDs are copied to each worker.
n_workers : int, optional
    Worker process count (default = ``cpu_count() - 1``).
verbose : bool
    Whether to print progress.

#### monte_carlo

```python
monte_carlo(self, config: 'MonteCarloConfig', duration: 'float', initial_state: 'list[float]', **kwargs: 'Any') -> 'list[ScenarioResult]'
```

Run Monte Carlo simulation with parameter uncertainty.

#### multi_parameter_sweep

```python
multi_parameter_sweep(self, parameter_configs: 'dict[str, list[float]]', duration: 'float', initial_state: 'list[float]', fixed_params: 'dict[str, Any] | None' = None, **kwargs: 'Any') -> 'list[ScenarioResult]'
```

Run a multi-parameter sweep (full factorial design).

#### parameter_sweep

```python
parameter_sweep(self, config: 'ParameterSweepConfig', duration: 'float', initial_state: 'list[float]', **kwargs: 'Any') -> 'list[ScenarioResult]'
```

Run a single-parameter sweep.

#### run_scenarios

```python
run_scenarios(self, scenarios: 'list[dict[str, Any]]', duration: 'float', initial_state: 'list[float]', dt: 'float' = 0.041666666666666664, compute_metrics: 'bool' = True, save_time_series: 'bool' = False) -> 'list[ScenarioResult]'
```

Run multiple scenarios in parallel.

Args:
    scenarios (List[Dict[str, Any]]): One parameter dict per scenario.
        Allowed keys are ``Q`` (feed rates), ``T_ad`` [K] and the
        calibration parameters in ``_CALIBRATION_PARAM_KEYS``; they
        are applied on top of the base model's own calibration.
    duration (float): Simulated time per scenario [days].
    initial_state (List[float]): Start state (41 elements).
    dt (float): Resolution of the saved time series [days]. Only used
        with ``save_time_series=True``; the final state does not
        depend on it.
    compute_metrics (bool): Compute gas, pH and loading metrics.
    save_time_series (bool): Keep the last ten points of gas and pH.

Returns:
    List[ScenarioResult]: One result per scenario, in input order.

Raises:
    ValueError: A scenario carries a key that is not a known
        parameter. A misspelt name would otherwise be ignored and
        every scenario of a sweep would return the same result.

#### summarize_results

```python
summarize_results(self, results: 'list[ScenarioResult]', metrics: 'list[str] | None' = None) -> 'dict[str, Any]'
```

Compute summary statistics across multiple scenarios.

## ScenarioResult

```python
ScenarioResult
```

Result from a single simulation scenario.

### Methods for ScenarioResult

#### __init__

```python
__init__(self, scenario_id: 'int', parameters: 'dict[str, Any]', success: 'bool', duration: 'float', final_state: 'list[float] | None' = None, time_series: 'dict[str, list[float]] | None' = None, metrics: 'dict[str, float]' = <factory>, error: 'str | None' = None, execution_time: 'float' = 0.0) -> None
```

Initialize self.  See help(type(self)) for accurate signature.

## ParameterSweepConfig

```python
ParameterSweepConfig
```

Configuration for a single-parameter sweep.

### Methods for ParameterSweepConfig

#### __init__

```python
__init__(self, parameter_name: 'str', values: 'list[float]', other_params: 'dict[str, Any]' = <factory>) -> None
```

Initialize self.  See help(type(self)) for accurate signature.

## MonteCarloConfig

```python
MonteCarloConfig
```

Configuration for Monte Carlo simulation.

### Methods for MonteCarloConfig

#### __init__

```python
__init__(self, n_samples: 'int', parameter_distributions: 'dict[str, tuple[float, float]]', fixed_params: 'dict[str, Any]' = <factory>, seed: 'int | None' = None) -> None
```

Initialize self.  See help(type(self)) for accurate signature.

