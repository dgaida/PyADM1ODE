# Settings through an API

What an operator may change on a running plant without touching code lives in
`pyadm1.settings`: the ADM1 parameter overrides, temperature and feed of every
digester, its ODE solver options, the CHP ratings and the substrate prices.
A service above the package (REST or MCP) reads and changes these settings;
who may change what is decided in that layer, not here.

The same module also holds the framework that the calibration, estimation and
control packages use for their own settings, so every package offers one API:

| Part | pyadm1 | What it does |
| --- | --- | --- |
| Root model | `PlantSettings` | Validates values, converts to and from JSON, describes itself (`describe()`) |
| `read_settings(target)` | from a `BiogasPlant` | The current values of the running object |
| `apply_settings(target, settings)` | into a `BiogasPlant` | Puts settings into the running object |
| `SettingsService` | | Versions with author and reason, changes as merge patch, rollback, guard limits |
| `SettingsBound` | | Keeps a running object on the newest version |

```text
Server (later) ──► SettingsService ──► SettingsStore (file or memory)
                        │
                        └──► SettingsBound ──► apply_settings ──► BiogasPlant
```

## The plant settings

```python
from pyadm1.settings import PlantSettings, apply_settings, read_settings

settings = read_settings(plant)
settings.to_document()
# {"T_ambient": 288.15, "T_ground": 283.15,
#  "digesters": {"F1": {"T_ad": 313.15, "Q_substrates": [15.0, 10.0],
#                       "adm1": {"k_dis_PS": 0.045}, "solver": {"method": "BDF", ...}}},
#  "chps": {"chp": {"P_el_nom": 500.0, "eta_el": 0.4, "eta_th": 0.45}},
#  "substrate_costs": {"maize_silage": 40.0, "cattle_manure": 2.0}}
```

| Field | Content |
| --- | --- |
| `T_ambient`, `T_ground` | Temperatures the heat losses use [K] |
| `digesters.<id>.T_ad` | Operating temperature [K] |
| `digesters.<id>.Q_substrates` | Feed per substrate in the order of the feedstock; `null` keeps the feed |
| `digesters.<id>.adm1` | ADM1 parameter overrides `{name: value}`; only the names of `ADMParams.calibration_parameter_names()` are accepted, a name that is left out returns to the model default |
| `digesters.<id>.solver` | `method`, `rtol`, `atol`, `max_step_fraction` of `solve_ivp` in `Digester.step` |
| `chps.<id>` | `P_el_nom`, `eta_el`, `eta_th` |
| `substrate_costs` | Price per substrate [EUR/t FM] |

- **Unknown fields and names are rejected**, so a typo fails at once, with the  
  dotted path of the field in the message.  
- **Everything is stored complete**: a version keeps its meaning when a default  
  in the code changes later.  
- **The layout is not a setting.** Which components a plant has, their volumes  
  and connections are configuration, built with `PlantConfigurator` and saved
  with `BiogasPlant.to_json()`. The state of the digesters is not a setting
  either; `apply_settings` keeps it, so a changed temperature or feed takes
  effect from the next step on.  
- `digester.adm1.get_effective_parameters()` returns the parameter values the  
  ODE currently uses, overrides and defaults together; `get_calibration_parameters()`
  returns only the overrides.

## Changes

A change is a JSON merge patch (RFC 7396): only the fields that change, nested
like the settings. `None` (JSON `null`) removes a field, which then falls back
to its default.

```python
from pyadm1.settings import JsonlSettingsStore, PlantSettings, SettingsService

service = SettingsService(JsonlSettingsStore("settings/demo/history.jsonl", PlantSettings), initial=read_settings(plant))
service.apply(
    {"digesters": {"F1": {"T_ad": 311.15, "adm1": {"k_dis_PS": 0.04}}}},
    author="tyn",
    reason="Winter operation",
)
service.diff(1)        # [SettingsChange('digesters.F1.T_ad', 313.15, 311.15), ...]
service.rollback(1, author="tyn", reason="Back to the start")
```

- `validate(patch)` checks without storing, `changes(patch)` lists the values a  
  change would alter, `replace(settings, ...)` stores complete settings, e.g.
  values read from the plant.  
- A change without effect stores no version.  
- With `expected_version` a change is stored only if nobody changed the  
  settings in between (`SettingsConflictError`).  
- Errors come as `SettingsValidationError` with one readable line per problem,  
  e.g. `digesters.F1.adm1: unknown ADM1 parameter(s) ['k_dis_PSX']`.  
- `describe()` returns the JSON schema of the settings, with a description on  
  every field, for a client to show.

## Versions

Every change creates a new, complete version (`SettingsVersion`): number,
parent, time (UTC), author, reason, kind (`initial`, `change`, `rollback`) and
the settings. Nothing is overwritten; a rollback is a new version with old
content.

| Store | Purpose |
| --- | --- |
| `JsonlSettingsStore(path, model)` | One JSON line per version in a file that only grows; a lock file orders several processes on one machine |
| `InMemorySettingsStore(model)` | In memory, for tests and studies |

A database store only has to implement `SettingsStore`: `versions()`,
`latest()`, `append(version)` and the `model` attribute.

## Guard limits

Guards are bounds that settings changed through the API must keep, written in
a YAML file nested like the settings, with a rule at every leaf:

```yaml
digesters:
  "*":                       # every digester
    T_ad: {ge: 293.15, le: 333.15, status: proposed, reason: "Mesophilic or thermophilic"}
    adm1:
      k_dis_PS: {ge: 0.005, le: 0.5, status: proposed, reason: "Plausible range"}
chps:
  "*":
    eta_el: {le: 0.5}
```

```python
from pyadm1.settings import Guards

service = SettingsService(store, guards=Guards.load("config/guard_limits.yaml"))
```

Rules: `ge` (at least), `le` (at most), `fixed` (exactly). `status` is
`proposed` until a rule has been discussed, then `agreed`; `reason` is
documentation. The service checks every version against the guards, the first
one included; the API has no way to change the file. pyadm1 ships no guard
file; a service that uses none passes `Guards.none()` or nothing.

## Binding to a plant

```python
from pyadm1.settings import SettingsBound, apply_settings

bound = SettingsBound(plant, service, apply_settings)
bound.sync()            # applies the newest version if it is not applied yet
bound.applied_version   # e.g. 2
```

`SettingsBound` passes every other attribute to the plant. The extension
packages subclass it so that their main call (`calibrate`, `run`, `solve`)
syncs first.

## The same API in the extension packages

| Package | Root model | Target of `read_settings` / `apply_settings` |
| --- | --- | --- |
| pyadm1 | `PlantSettings` | `BiogasPlant` |
| PyADM1ODE_calibration | `CalibrationSettings` | calibrators |
| PyADM1ODE_estimate | `EstimationSettings` | estimators |
| PyADM1ODE_control | `ControlSettings` | NMPC controllers |

Every package re-exports the service, the stores and the guards from its own
`settings` module, so a client imports from one place per package.

## Limits

- Roles and rights (who may change what) are not part of these packages.  
- The file store is meant for one machine; several machines or containers  
  without a shared disk need a database store.  
- A version is checked again when it is read: a stored name that the code no  
  longer knows cannot be loaded.
