# Einstellungen über eine API

Was ein Betreiber an einer laufenden Anlage ändern darf, ohne Code anzufassen,
liegt in `pyadm1.settings`: die ADM1-Parameterüberschreibungen, Temperatur und
Fütterung jedes Fermenters, dessen Solver-Optionen, die BHKW-Daten und die
Substratpreise. Ein Dienst über dem Paket (REST oder MCP) liest und ändert
diese Einstellungen; wer was ändern darf, entscheidet diese Schicht, nicht das
Paket.

Dasselbe Modul enthält auch das Gerüst, das die Pakete für Kalibrierung,
Schätzung und Regelung für ihre eigenen Einstellungen nutzen. Jedes Paket
bietet damit dieselbe API:

| Teil | pyadm1 | Aufgabe |
| --- | --- | --- |
| Wurzelmodell | `PlantSettings` | Prüft Werte, wandelt von und nach JSON, beschreibt sich selbst (`describe()`) |
| `read_settings(ziel)` | aus einer `BiogasPlant` | Die aktuellen Werte des laufenden Objekts |
| `apply_settings(ziel, settings)` | in eine `BiogasPlant` | Setzt Einstellungen in das laufende Objekt |
| `SettingsService` | | Versionen mit Autor und Grund, Änderungen als Merge-Patch, Rollback, Schutzgrenzen |
| `SettingsBound` | | Hält ein laufendes Objekt auf der neuesten Version |

```text
Server (später) ──► SettingsService ──► SettingsStore (Datei oder Speicher)
                         │
                         └──► SettingsBound ──► apply_settings ──► BiogasPlant
```

## Die Anlageneinstellungen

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

| Feld | Inhalt |
| --- | --- |
| `T_ambient`, `T_ground` | Temperaturen für die Wärmeverluste [K] |
| `digesters.<id>.T_ad` | Betriebstemperatur [K] |
| `digesters.<id>.Q_substrates` | Fütterung je Substrat in der Reihenfolge des Feedstocks; `null` lässt die Fütterung unverändert |
| `digesters.<id>.adm1` | ADM1-Parameterüberschreibungen `{name: wert}`; erlaubt sind nur die Namen aus `ADMParams.calibration_parameter_names()`, ein fehlender Name fällt auf den Modellstandard zurück |
| `digesters.<id>.solver` | `method`, `rtol`, `atol`, `max_step_fraction` von `solve_ivp` in `Digester.step` |
| `chps.<id>` | `P_el_nom`, `eta_el`, `eta_th` |
| `substrate_costs` | Preis je Substrat [EUR/t FM] |

- **Unbekannte Felder und Namen werden abgelehnt**, ein Tippfehler fällt also  
  sofort auf, mit dem Pfad des Feldes in der Meldung.  
- **Gespeichert wird vollständig**: Eine Version behält ihre Bedeutung, auch  
  wenn sich später ein Standardwert im Code ändert.  
- **Der Aufbau ist keine Einstellung.** Welche Komponenten eine Anlage hat,  
  ihre Volumen und Verbindungen sind Konfiguration; sie wird mit
  `PlantConfigurator` gebaut und mit `BiogasPlant.to_json()` gespeichert. Auch
  der Zustand der Fermenter ist keine Einstellung; `apply_settings` behält ihn,
  eine geänderte Temperatur oder Fütterung wirkt ab dem nächsten Schritt.  
- `digester.adm1.get_effective_parameters()` liefert die Parameterwerte, die  
  die ODE gerade nutzt, Überschreibungen und Standardwerte zusammen;
  `get_calibration_parameters()` nur die Überschreibungen.

## Änderungen

Eine Änderung ist ein JSON Merge Patch (RFC 7396): nur die Felder, die sich
ändern, verschachtelt wie die Einstellungen. `None` (JSON `null`) entfernt ein
Feld; es gilt dann der Standardwert.

```python
from pyadm1.settings import JsonlSettingsStore, PlantSettings, SettingsService

service = SettingsService(JsonlSettingsStore("settings/demo/history.jsonl", PlantSettings), initial=read_settings(plant))
service.apply(
    {"digesters": {"F1": {"T_ad": 311.15, "adm1": {"k_dis_PS": 0.04}}}},
    author="tyn",
    reason="Winterbetrieb",
)
service.diff(1)        # [SettingsChange('digesters.F1.T_ad', 313.15, 311.15), ...]
service.rollback(1, author="tyn", reason="Zurück zum Ausgangsstand")
```

- `validate(patch)` prüft ohne zu speichern, `changes(patch)` zeigt die  
  geänderten Werte, `replace(settings, ...)` speichert vollständige
  Einstellungen, z. B. aus der Anlage gelesene Werte.  
- Eine Änderung ohne Wirkung legt keine Version an.  
- Mit `expected_version` wird nur gespeichert, wenn niemand in der  
  Zwischenzeit geändert hat (`SettingsConflictError`).  
- Fehler kommen als `SettingsValidationError` mit einer lesbaren Zeile je  
  Problem, z. B. `digesters.F1.adm1: unknown ADM1 parameter(s) ['k_dis_PSX']`.  
- `describe()` liefert das JSON-Schema der Einstellungen mit einer  
  Beschreibung je Feld, damit ein Client es anzeigen kann.

## Versionen

Jede Änderung legt eine neue, vollständige Version an (`SettingsVersion`):
Nummer, Vorgänger, Zeitpunkt (UTC), Autor, Grund, Art (`initial`, `change`,
`rollback`) und die Einstellungen. Nichts wird überschrieben; ein Rollback ist
eine neue Version mit altem Inhalt.

| Speicher | Zweck |
| --- | --- |
| `JsonlSettingsStore(pfad, modell)` | Eine JSON-Zeile je Version in einer Datei, die nur wächst; eine Sperrdatei ordnet mehrere Prozesse auf einem Rechner |
| `InMemorySettingsStore(modell)` | Im Speicher, für Tests und Studien |

Ein Datenbank-Speicher muss nur `SettingsStore` umsetzen: `versions()`,
`latest()`, `append(version)` und das Attribut `model`.

## Schutzgrenzen

Schutzgrenzen sind Grenzen, die über die API geänderte Einstellungen einhalten
müssen. Sie stehen in einer YAML-Datei, verschachtelt wie die Einstellungen,
mit einer Regel an jedem Blatt:

```yaml
digesters:
  "*":                       # jeder Fermenter
    T_ad: {ge: 293.15, le: 333.15, status: proposed, reason: "Mesophil oder thermophil"}
    adm1:
      k_dis_PS: {ge: 0.005, le: 0.5, status: proposed, reason: "Plausibler Bereich"}
chps:
  "*":
    eta_el: {le: 0.5}
```

```python
from pyadm1.settings import Guards

service = SettingsService(store, guards=Guards.load("config/guard_limits.yaml"))
```

Regeln: `ge` (mindestens), `le` (höchstens), `fixed` (genau). `status` ist
`proposed`, bis eine Regel besprochen ist, danach `agreed`; `reason` ist
Dokumentation. Der Service prüft jede Version dagegen, auch die erste; die API
kann die Datei nicht ändern. pyadm1 liefert keine Schutzgrenzen mit; ein
Dienst ohne Grenzen übergibt `Guards.none()` oder nichts.

## Anbindung an eine Anlage

```python
from pyadm1.settings import SettingsBound, apply_settings

bound = SettingsBound(plant, service, apply_settings)
bound.sync()            # übernimmt die neueste Version, falls noch nicht geschehen
bound.applied_version   # z. B. 2
```

`SettingsBound` reicht alle anderen Attribute an die Anlage durch. Die
Erweiterungspakete leiten davon ab, sodass ihr Hauptaufruf (`calibrate`,
`run`, `solve`) vorher synchronisiert.

## Dieselbe API in den Erweiterungen

| Paket | Wurzelmodell | Ziel von `read_settings` / `apply_settings` |
| --- | --- | --- |
| pyadm1 | `PlantSettings` | `BiogasPlant` |
| PyADM1ODE_calibration | `CalibrationSettings` | Kalibratoren |
| PyADM1ODE_estimate | `EstimationSettings` | Schätzer |
| PyADM1ODE_control | `ControlSettings` | NMPC-Regler |

Jedes Paket exportiert Service, Speicher und Schutzgrenzen aus seinem eigenen
`settings`-Modul, ein Client importiert also je Paket aus einer Stelle.

## Grenzen

- Rollen und Rechte (wer darf was ändern) sind nicht Teil dieser Pakete.  
- Der Datei-Speicher ist für einen Rechner gedacht. Mehrere Rechner oder  
  Container ohne gemeinsames Laufwerk brauchen einen Datenbank-Speicher.  
- Eine Version wird beim Lesen neu geprüft. Ein gespeicherter Name, den der  
  Code nicht mehr kennt, lässt sich nicht mehr laden.
