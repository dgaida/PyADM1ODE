# Biological Components

Components for biological conversion processes in biogas plants.

## Digester

The main fermenter that implements the ADM1 model for anaerobic digestion.

### Parameters

```python
from pyadm1.configurator.plant_configurator import PlantConfigurator

configurator.add_digester(
    digester_id="main_digester",      # Unique identifier
    V_liq=2000.0,                     # Liquid volume [m³]
    V_gas=300.0,                      # Gas headspace [m³]
    T_ad=308.15,                      # Operating temperature [K]
    name="Main Digester",             # Readable name
    Q_substrates=[15, 10],            # Feed rate per substrate of the feedstock [t FM/d]
    adm1_state=None,                  # Custom 41-element initial state (optional)
)
```

The initial state is built from the feedstock and the feed rates as a
pre-inoculated steady-state estimate; `adm1_state` replaces it. With the default
`Feedstock` convention (`simba_q_convention=True`) the feed rates are tonnes of
fresh matter per day. `add_digester` returns the digester and a one-line
description of how the initial state was determined; the gas storage it creates
is the plant component `<digester_id>_storage`.

### Tank Geometry

Besides the volumes, the digester carries a diameter and a roof type. Only the
diameter is an input; every height is derived from it and the volumes.

```python
configurator.add_digester(
    "main_digester",
    V_liq=3000.0,
    V_gas=175.0,
    diameter=20.0,          # Inner diameter [m]; estimated when omitted
    roof_type="membrane",   # "membrane", "concrete", "steel" or "open"
)
```

When `diameter` is omitted it is estimated from `V_liq + V_gas` as a cylinder
with `H = 0.4 * D`, and `digester.diameter_estimated` is `True`.

| Roof type           | Gas headspace                    | `height` (wall)               | `roof_height`            |
|---------------------|----------------------------------|-------------------------------|--------------------------|
| `membrane`          | In a dome above the wall         | `V_liq / base_area`           | Spherical cap of `V_gas` |
| `concrete`, `steel` | Inside the cylinder, flat cover  | `(V_liq + V_gas) / base_area` | 0                        |
| `open`              | None (uncovered digestate store) | `V_liq / base_area`           | 0                        |

Derived read-only properties: `base_area`, `liquid_height`, `height`,
`roof_height`, `total_height`, `wall_area`, `roof_area`.

### Heat Loss (k-values)

`k_wall`, `k_roof` and `k_ground` are optional heat transfer coefficients
(U-values) in W/(m²·K): the heat lost per square metre of wall, roof or floor
slab and per kelvin of temperature difference. Together with the derived
surfaces they give the overall heat loss coefficient

```text
UA = (k_wall · wall_area + k_roof · roof_area + k_ground · base_area) / 1000   [kW/K]
```

available as `digester.heat_loss_coefficient`.

```python
configurator.add_digester(
    "main_digester", V_liq=3000.0, V_gas=175.0, diameter=20.0, roof_type="concrete",
    k_wall=0.4,     # insulated concrete wall
    k_roof=0.25,    # insulated cover
    k_ground=1.9,   # uninsulated floor slab
)   # -> heat_loss_coefficient ≈ 0.93 kW/K
```

| k-values given | `heat_loss_coefficient`                                           |
|----------------|-------------------------------------------------------------------|
| None           | `None` – the heating system keeps its flat default                |
| All            | Sum over wall, roof and floor (no roof term for `open` tanks)     |
| Some           | Sum over the given surfaces only, with a `UserWarning` (too low)  |

A heating system picks the value up once it is connected to the digester, see
[Energy components](energy.md).

### Sizing Guidelines

| Plant size | V_liq [m³] | V_gas [m³] | Feed rate [m³/d] | HRT [days] |
|------------|------------|------------|------------------|------------|
| Small      | 300–800    | 50–120     | 10–25            | 20–40      |
| Medium     | 1000–3000  | 150–450    | 25–75            | 25–45      |
| Large      | 3000–8000  | 450–1200   | 75–200           | 30–50      |

### Temperature Options

```python
# Psychrophilic (rare in practice)
T_psychro = 298.15  # 25 °C

# Mesophilic (most common)
T_meso = 308.15     # 35 °C

# Thermophilic (fiber-rich substrates)
T_thermo = 328.15   # 55 °C
```

The default is `315.15 K` (42 °C) — consistent across `ADM1`, `Digester` and
`PlantConfigurator.add_digester`.

#### Changing the temperature later

`T_ad` can be changed at any time. Ten derived ADM1 constants (kinetics,
inhibition, Henry coefficients, gas pressures) are recomputed, and any
calibration overrides are re-applied afterwards:

```python
digester.T_ad = 328.15                      # short form; recomputes everything
digester.set_temperature(328.15)            # equivalent, explicit
digester.set_temperature(328.15, rebuild_state=True)  # re-derive initial state
```

Without `rebuild_state` the biological state is kept and the biology follows the
new temperature as a transient — the way a real plant behaves. With
`rebuild_state=True` the settled state is re-derived at the new temperature; the
result is identical to a digester built at that temperature from the start.

!!! tip "Keep the heating in sync"
    `HeatingSystem.target_temperature` shares the same `315.15 K` default but is
    **not** linked to `T_ad`. When running the digester at a different
    temperature, adjust the attached heating as well:

    ```python
    digester.set_temperature(328.15)
    heating.target_temperature = 328.15
    ```

### Supplying substrates later

The feedstock is optional: lay out the plant structure first and add the
substrates later — useful when the structure is known before the feed is.

```python
cfg = PlantConfigurator(plant)                    # no feedstock
cfg.add_digester("F1", V_liq=3325, V_gas=870)     # builds and initializes

cfg.set_feedstock(feedstock, Q_substrates={"F1": [40, 10]})
```

`set_feedstock` attaches the feedstock, sets the feed rates and derives the
initial state from the new blend — the result is identical to a digester built
with the feedstock from the start. A plain assignment
(`digester.feedstock = fs`) changes the influent but keeps the old state.

The influent composition is never frozen: on every step it is the flow-weighted
blend of the substrates at the current `Q_substrates`. Changing the substrate
mix during a run therefore changes both the flow and the composition of the
influent.

```python
plant.step(dt=1.0)                                   # mix from initialisation
digester.Q_substrates = [25, 0]                      # maize only from now on
plant.step(dt=1.0)                                   # influent is pure maize
```

Only an influent set explicitly with `digester.adm1.set_influent_dataframe(df)`
overrides the blend (measured influent, fixed reference mix). The composition
then comes from that DataFrame and `Q_substrates` only sets the flow, until
`digester.adm1.clear_influent_dataframe()` or `set_feedstock` is called.

A digester without a feedstock can be created and initialized but not simulated;
`step()` then reports clearly:

```text
RuntimeError: ADM1 has no influent source: attach a Feedstock
(Digester.set_feedstock / PlantConfigurator.set_feedstock) or provide one
via set_influent_dataframe().
```

### Outputs

```python
outputs = digester.step(t, dt, inputs)
# Returns:
{
    'Q_out': 25.0,              # Outflow [m³/d]
    'state_out': [...],         # ADM1 state for next digester
    'Q_gas': 1250.5,           # Dry biogas [Nm³/d, 0 °C]
    'Q_ch4': 750.3,            # Methane [Nm³/d]
    'Q_co2': 475.2,            # CO2 [Nm³/d]
    'pH': 7.32,                # pH value
    'VFA': 2.45,               # Volatile fatty acids [g/L]
    'TAC': 8.50,               # Total alkalinity [g CaCO3/L]
    'TS': 9.8,                 # Total solids [% FM]
    'HRT': 42.0,               # Filtered retention time [d]
    'CH4_fraction': 0.60,      # Methane share of the biogas [-]
    'TAN': 2.3,                # Total ammonia nitrogen [g N/L]
    'pressure_bar': 1.02       # Headspace pressure [bar]
}
```

The step also returns the indicators an operator reads from laboratory
reports and the control system:

| Key | Unit | Meaning |
|-----|------|---------|
| `FOS_TAC` | – | `VFA / TAC`, the titrated FOS/TAC ratio; NaN whenever `TAC` is |
| `acetic_acid`, `propionic_acid`, `butyric_acid`, `valeric_acid` | g/L | Single acids as acid mass |
| `acetic_propionic_ratio` | mol/mol | Acetic over propionic acid; NaN without propionic acid |
| `NH4_N`, `NH3_N` | mg N/L | Ammonium and free ammonia; together they are `TAN` |
| `OLR` | kg VS/(m³·d) | Organic loading rate: VS of the fresh substrate over `V_liq` |
| `CH4_yield` | Nm³ CH₄/t VS | Methane per VS fed; NaN without feed |
| `CH4_productivity` | Nm³ CH₄/(m³·d) | Methane per liquid volume |
| `X_acidogens`, `X_acetogens`, `X_methanogens` | kg COD/m³ | Biomass groups (sugar, amino-acid and fatty-acid degraders; C4 and propionate degraders; acetate and hydrogen users) |
| `inhibition` | – | Dict of the inhibition factors, 1 = no inhibition |
| `P_reaction_heat` | kW | Heat released by the conversion, see [Heating System](energy.md#heating-system) |
| `Q_liquid_in` | m³/d | Liquid received from other tanks: effluent of an upstream digester and recirculate |
| `Q_recirculation` | m³/d | Recirculated share of `Q_liquid_in` |
| `recirculation_ratio` | – | `Q_recirculation` over the volume of fresh substrate; NaN without feed |
| `substrate_quality_fed` | – | Quality of each substrate slot relative to its analysis (1 = as analysed), from a tracked storage or `set_substrate_quality` |
| `T_liquid_in`, `TS_liquid_in` | K, % FM | Temperature and total solids of `Q_liquid_in`; NaN when unknown |

`OLR` and `CH4_yield` refer to the fresh substrate fed to this digester.
Liquid arriving from an upstream digester is not counted, so a post-digester
without its own feed reports `OLR = 0` and no yield. Both are NaN when an
influent table replaces the substrate composition.

The `inhibition` dict holds the product each uptake rate is multiplied with
(`I_su`, `I_aa`, `I_fa`, `I_c4`, `I_pro`, `I_ac`, `I_h2`) and its single
terms: pH (`I_pH_aa`, `I_pH_ac`, `I_pH_h2`), nitrogen limitation (`I_IN`),
hydrogen (`I_h2_fa`, `I_h2_c4`, `I_h2_pro`), free ammonia (`I_nh3`,
`I_nh3_pro`), undissociated acids (`I_HAc`, `I_HPr`) and CO₂ limitation of
the hydrogen users (`I_co2_h2`). The same values, together with the 24
process rates, come from `digester.adm1.process_diagnostics(state)`.

### Advanced Usage

**Multiple digesters in series:**

```python
# Hydrolysis + methanogenesis
configurator.add_digester("hydro", V_liq=500, T_ad=318.15,
                         Q_substrates=[15, 10, 0, 0, 0, 0, 0, 0, 0, 0])
configurator.add_digester("main", V_liq=2000, T_ad=308.15,
                         Q_substrates=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
configurator.connect("hydro", "main", "liquid")
```

**Recirculation:**

```python
configurator.connect("fermenter", "post_digester", "liquid")

# Return 10 m³/d from the post-digester to the fermenter
configurator.add_recirculation("post_digester", "fermenter", flow_rate=10.0)

# Or a share of the effluent, with a pump whose electricity is counted
configurator.add_recirculation("post_digester", "fermenter", fraction=0.3,
                               pump_id="recirculation_pump", pressure_head=20.0)
```

The recirculate is not a substrate with assumed properties. It is the
liquid of the tank it comes from, with all 37 concentrations of the ADM1
state: biomass, undegraded solids, acids, ammonium and buffer. The receiving
digester mixes it into its feed in proportion to the flows.

- **Flow split:** the recirculation is taken off the effluent first; the other liquid connections of the source share what is left. A pump cannot draw more than the source delivers.  
- **Loop order:** the plant steps the loop in forward order and hands the recirculate over one simulation step later. With hourly steps the delay is one hour.  
- **Throughput:** `Q_out` and `HRT` of the receiving digester include the recirculate. `HRT` is therefore the time per pass, not the time the substrate spends in the plant. `OLR` and `CH4_yield` still refer to the fresh substrate.  
- **Heat:** recirculate from a colder tank has to be warmed, see `Q_heat_inflow` of the [Heating System](energy.md#heating-system).  
- **Changing it at run time:** `flow_rate` and `split_fraction` of the returned `Connection` may be reassigned between steps.  

Unthickened recirculate does not hold biomass back: it carries the biomass
concentration of the tank it comes from, and it shortens the time per pass.
Use a [Separator](#separator) in the return line to recirculate press water
only.

**Custom initial state:**

```python
from pyadm1.core.adm1 import get_state_zero_from_csv

# 41 values: the 37 liquid-phase states and the four gas-phase pressures
state = get_state_zero_from_csv("data/initial_states/digester_initial8.csv")

configurator.add_digester("dig1", V_liq=2000, adm1_state=state)
```

### Calibration Parameters

The digester supports applying calibration parameters for model fitting:

```python
from pyadm1.components.biological import Digester

digester = Digester("dig1", feedstock, V_liq=2000)

# Apply calibration parameters
digester.apply_calibration_parameters({
    'k_dis': 0.55,      # Disintegration rate
    'Y_su': 0.105,      # Yield coefficient for sugars
    'k_hyd_ch': 11.0    # Hydrolysis rate for carbohydrates
})

# Retrieve current parameters
params = digester.get_calibration_parameters()
print(params)

# Clear parameters (back to defaults)
digester.clear_calibration_parameters()
```

## Separator

Solid–liquid separation for digestate processing (stub for future implementation).

```python
from pyadm1.components.biological import Separator

separator = Separator(
    component_id="sep1",
    separation_efficiency=0.95  # 95% solids separation
)
```

**Use case:** Models mechanical (screw press, centrifuge) or gravity separation with configurable separation efficiency.

## Example: Two-Stage Digestion System

```python
from pyadm1.configurator import BiogasPlant, PlantConfigurator
from pyadm1.substrates import Feedstock

# Setup
feedstock = Feedstock(feeding_freq=48)
plant = BiogasPlant("Two-Stage Plant")
config = PlantConfigurator(plant, feedstock)

# Stage 1: Thermophilic hydrolysis
hydro, _ = config.add_digester(
    "hydrolysis",
    V_liq=500,
    V_gas=75,
    T_ad=328.15,  # 55 °C
    Q_substrates=[15, 10, 0, 0, 0, 0, 0, 0, 0, 0]
)

# Stage 2: Mesophilic methanogenesis
main, _ = config.add_digester(
    "methanogenesis",
    V_liq=2000,
    V_gas=300,
    T_ad=308.15,  # 35 °C
    Q_substrates=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Input only from stage 1
)

# Connect digesters
config.connect("hydrolysis", "methanogenesis", "liquid")

# Energy system
config.add_chp("chp1", P_el_nom=500)
config.add_heating("heat_hydro", target_temperature=328.15, heat_loss_coefficient=0.3)
config.add_heating("heat_main", target_temperature=308.15, heat_loss_coefficient=0.5)

# Auto-connections
config.auto_connect_digester_to_chp("hydrolysis", "chp1")
config.auto_connect_digester_to_chp("methanogenesis", "chp1")
config.auto_connect_chp_to_heating("chp1", "heat_hydro")
config.auto_connect_chp_to_heating("chp1", "heat_main")

# Simulate
plant.initialize()
results = plant.simulate(duration=100, dt=1/24, save_interval=1.0)

# Analyze results
final = results[-1]
print(f"Hydrolysis biogas: {final['components']['hydrolysis']['Q_gas']:.1f} m³/d")
print(f"Main biogas: {final['components']['methanogenesis']['Q_gas']:.1f} m³/d")
print(f"Total methane: {final['components']['hydrolysis']['Q_ch4'] + final['components']['methanogenesis']['Q_ch4']:.1f} m³/d")
print(f"pH hydrolysis: {final['components']['hydrolysis']['pH']:.2f}")
print(f"pH main: {final['components']['methanogenesis']['pH']:.2f}")
```

## Process Monitoring

### Key Process Indicators

```python
def monitor_digester_health(results, digester_id):
    """Monitor digester health via process indicators."""

    for result in results:
        digester_data = result['components'][digester_id]

        # Check pH
        pH = digester_data['pH']
        if pH < 6.8:
            print(f"Warning: Low pH ({pH:.2f}) - acidification risk")
        elif pH > 8.0:
            print(f"Warning: High pH ({pH:.2f}) - possible ammonia inhibition")

        # VFA/TAC ratio (NaN when TAC is not defined)
        VFA_TAC = digester_data['FOS_TAC']

        if VFA_TAC > 0.4:
            print(f"Warning: High VFA/TAC ratio ({VFA_TAC:.2f}) - process instability")

        # Gas production
        Q_gas = digester_data['Q_gas']
        if Q_gas < 500:  # example threshold
            print(f"Warning: Low gas production ({Q_gas:.1f} m³/d)")

monitor_digester_health(results, "methanogenesis")
```

### Optimal Operating Ranges

| Parameter | Optimal | Acceptable | Critical |
|-----------|---------|------------|----------|
| pH | 7.0–7.5 | 6.8–8.0 | <6.8 or >8.0 |
| VFA [g/L] | 0.5–2.0 | 2.0–4.0 | >4.0 |
| VFA/TAC | 0.2–0.3 | 0.3–0.4 | >0.4 |
| TAC [g CaCO3/L] | 5.0–10.0 | 4.0–12.0 | <4.0 |
| Temp. mesophilic [°C] | 35–38 | 32–40 | <30 or >42 |
| Temp. thermophilic [°C] | 52–55 | 48–58 | <45 or >60 |

## Troubleshooting

### Low pH Value

**Causes:**  
- Organic loading rate (OLR) too high  
- Insufficient buffer capacity  
- Sudden substrate change  

**Solutions:**

```python
# Reduce organic loading
Q = [10, 8, 0, 0, 0, 0, 0, 0, 0, 0]  # reduced from [15, 10, ...]

# Or add lime buffer
Q = [15, 10, 0, 0, 0, 0, 0, 1, 0, 0]  # 1 m³/d lime
```

### Foaming

**Causes:**  
- High protein content in substrate  
- Sudden pH changes  
- High VFA concentrations  

**Solutions:**  
- Reduce protein-rich substrates  
- Stabilize pH via buffering  
- Implement anti-foam measures  

### Low Gas Production

**Causes:**  
- Low organic loading  
- Poor substrate quality  
- Inhibition (NH3, H2S, heavy metals)  
- Hydraulic retention time too short  

**Diagnosis:**

```python
def diagnose_low_gas_production(digester_outputs):
    """Diagnose causes of low gas production."""

    Q_gas = digester_outputs['Q_gas']
    Q_in = sum(Q_substrates)  # total input

    # Specific gas yield
    specific_gas = Q_gas / Q_in if Q_in > 0 else 0

    if specific_gas < 0.5:  # m³ biogas / m³ input
        print("Low specific gas yield - possible causes:")
        print("- Poor substrate quality")
        print("- Inhibition")
        print("- Process instability")

    # Check methane content
    CH4_content = digester_outputs['Q_ch4'] / Q_gas if Q_gas > 0 else 0

    if CH4_content < 0.55:
        print(f"Low methane content ({CH4_content:.1%}) - possible air ingress or CO2 stripping")

diagnose_low_gas_production(digester.outputs_data)
```

## Best Practices

1. **Start with realistic operating parameters**  
   - Use typical HRT values (30–40 days)  
   - Start with moderate OLR (2–4 kg VS/m³/d)  

2. **Monitor critical parameters**  
   - pH should be stable (±0.2)  
   - VFA/TAC ratio < 0.4  
   - Methane content > 55%  

3. **Implement buffering systems**  
   - Add lime or other buffers at low pH  
   - Maintain TAC > 4 g CaCO3/L  

4. **Use two-stage systems for difficult substrates**  
   - Thermophilic hydrolysis for fiber-rich substrates  
   - Mesophilic methanogenesis for stable gas production  

5. **Calibrate the model with real data**  
   - Use calibration parameters for more accurate predictions  
   - Validate against operational data  

## Next Steps

- [Energy Components](energy.md): CHP and heating systems  
- [Mechanical Components](mechanical.md): Pumps and mixers  
- [Feeding Components](feeding.md): Storage and dosing  
- [API Reference](../../api/biological.md): Detailed class documentation  
