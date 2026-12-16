# Biologische Komponenten

Komponenten für biologische Umwandlungsprozesse in Biogasanlagen.

## Digester

Der Hauptfermenter, der das ADM1-Modell für anaerobe Vergärung implementiert.

### Parameter

```python
from pyadm1.configurator.plant_configurator import PlantConfigurator

configurator.add_digester(
    digester_id="main_digester",      # Eindeutige Kennung
    V_liq=2000.0,                     # Flüssigvolumen [m³]
    V_gas=300.0,                      # Gasraum [m³]
    T_ad=308.15,                      # Betriebstemperatur [K]
    name="Hauptfermenter",            # Lesbarer Name
    Q_substrates=[15, 10],            # Fütterungsmenge je Substrat des Feedstocks [t FM/d]
    adm1_state=None,                  # Eigener Anfangszustand mit 41 Werten (optional)
)
```

Der Anfangszustand wird aus dem Feedstock und den Fütterungsmengen als
vorgeimpfte Schätzung des stationären Zustands gebildet; `adm1_state` ersetzt
ihn. Mit der Standardkonvention des `Feedstock` (`simba_q_convention=True`)
sind die Fütterungsmengen Tonnen Frischmasse pro Tag. `add_digester` gibt den
Fermenter und eine einzeilige Beschreibung zurück, wie der Anfangszustand
bestimmt wurde; der dabei angelegte Gasspeicher ist die Anlagenkomponente
`<digester_id>_storage`.

### Behältergeometrie

Neben den Volumina kennt der Fermenter einen Durchmesser und einen Dachtyp. Nur
der Durchmesser ist eine Eingabe; alle Höhen werden daraus und aus den Volumina
abgeleitet.

```python
configurator.add_digester(
    "main_digester",
    V_liq=3000.0,
    V_gas=175.0,
    diameter=20.0,          # Innendurchmesser [m]; wird geschätzt, falls nicht angegeben
    roof_type="membrane",   # "membrane", "concrete", "steel" oder "open"
)
```

Fehlt `diameter`, wird er aus `V_liq + V_gas` als Zylinder mit `H = 0.4 * D`
geschätzt, und `digester.diameter_estimated` ist `True`.

| Dachtyp             | Gasraum                                | `height` (Wand)               | `roof_height`            |
|---------------------|----------------------------------------|-------------------------------|--------------------------|
| `membrane`          | In einer Kuppel über der Wand          | `V_liq / base_area`           | Kugelkappe mit `V_gas`   |
| `concrete`, `steel` | Im Zylinder unter einer flachen Decke  | `(V_liq + V_gas) / base_area` | 0                        |
| `open`              | Keiner (offenes Gärrestlager)          | `V_liq / base_area`           | 0                        |

Abgeleitete, nur lesbare Eigenschaften: `base_area`, `liquid_height`, `height`,
`roof_height`, `total_height`, `wall_area`, `roof_area`.

### Wärmeverlust (k-Werte)

`k_wall`, `k_roof` und `k_ground` sind optionale Wärmedurchgangskoeffizienten
(U-Werte) in W/(m²·K): der Wärmeverlust pro Quadratmeter Wand, Dach bzw.
Bodenplatte und pro Kelvin Temperaturdifferenz. Zusammen mit den abgeleiteten
Flächen ergeben sie den Gesamt-Wärmeverlustkoeffizienten

```text
UA = (k_wall · wall_area + k_roof · roof_area + k_ground · base_area) / 1000   [kW/K]
```

abrufbar als `digester.heat_loss_coefficient`.

```python
configurator.add_digester(
    "main_digester", V_liq=3000.0, V_gas=175.0, diameter=20.0, roof_type="concrete",
    k_wall=0.4,     # gedämmte Betonwand
    k_roof=0.25,    # gedämmte Decke
    k_ground=1.9,   # ungedämmte Bodenplatte
)   # -> heat_loss_coefficient ≈ 0.93 kW/K
```

| Angegebene k-Werte | `heat_loss_coefficient`                                              |
|--------------------|----------------------------------------------------------------------|
| Keine              | `None` – das Heizsystem behält seinen pauschalen Standardwert        |
| Alle               | Summe über Wand, Dach und Boden (kein Dachterm bei `open`)           |
| Einige             | Summe nur über die angegebenen Flächen, mit `UserWarning` (zu klein) |

Ein Heizsystem übernimmt den Wert, sobald es mit dem Fermenter verbunden ist,
siehe [Energiekomponenten](energy.md).

### Dimensionierungsrichtlinien

| Anlagengröße | V_liq [m³] | V_gas [m³] | Fütterungsrate [m³/d] | HRT [Tage] |
|--------------|------------|------------|------------------|------------|
| Klein        | 300-800    | 50-120     | 10-25            | 20-40      |
| Mittel       | 1000-3000  | 150-450    | 25-75            | 25-45      |
| Groß         | 3000-8000  | 450-1200   | 75-200           | 30-50      |

### Temperaturoptionen

```python
# Psychrophil (selten in der Praxis)
T_psychro = 298.15  # 25°C

# Mesophil (am häufigsten)
T_meso = 308.15     # 35°C

# Thermophil (faserreiche Substrate)
T_thermo = 328.15   # 55°C
```

Der Standardwert ist `315.15 K` (42 °C) — einheitlich in `ADM1`, `Digester` und
`PlantConfigurator.add_digester`.

#### Temperatur nachträglich ändern

`T_ad` lässt sich jederzeit anpassen. Zehn abgeleitete ADM1-Konstanten (Kinetik,
Inhibition, Henry-Koeffizienten, Gasdrücke) werden dabei neu berechnet, und
gesetzte Kalibrierungsparameter werden anschließend wieder aufgelegt:

```python
digester.T_ad = 328.15                      # kurz: setzt alles Abgeleitete neu
digester.set_temperature(328.15)            # gleichbedeutend, explizit
digester.set_temperature(328.15, rebuild_state=True)  # Startzustand neu ableiten
```

Ohne `rebuild_state` bleibt der biologische Zustand erhalten und die Biologie
folgt der neuen Temperatur als Übergang — so wie in einer realen Anlage. Mit
`rebuild_state=True` wird der eingefahrene Zustand bei der neuen Temperatur neu
abgeleitet; das Ergebnis ist identisch zu einem direkt bei dieser Temperatur
gebauten Fermenter.

!!! tip "Heizung mitziehen"
    `HeatingSystem.target_temperature` hat denselben Standardwert `315.15 K`, ist
    aber **nicht** an `T_ad` gekoppelt. Wer den Fermenter auf eine andere
    Temperatur setzt, muss die zugehörige Heizung mit anpassen:

    ```python
    digester.set_temperature(328.15)
    heating.target_temperature = 328.15
    ```

### Substrate später nachreichen

Der Feedstock ist optional: Anlagenstruktur zuerst aufbauen, Substrate später
ergänzen — praktisch, wenn die Struktur früher feststeht als die Fütterung.

```python
cfg = PlantConfigurator(plant)                    # ohne Feedstock
cfg.add_digester("F1", V_liq=3325, V_gas=870)     # baut und initialisiert

cfg.set_feedstock(feedstock, Q_substrates={"F1": [40, 10]})
```

`set_feedstock` hängt den Feedstock an, setzt die Fütterungsraten und leitet den
Startzustand aus der neuen Mischung ab — das Ergebnis ist identisch zu einem von
Anfang an mit Feedstock gebauten Fermenter. Eine einfache Zuweisung
(`digester.feedstock = fs`) ändert den Zulauf, behält aber den alten Zustand.

Die Zulaufzusammensetzung wird nie eingefroren: In jedem Schritt ist sie die
durchflussgewichtete Mischung der Substrate bei den aktuellen `Q_substrates`.
Eine geänderte Substratmischung ändert während eines Laufs also Durchfluss und
Zusammensetzung des Zulaufs.

```python
plant.step(dt=1.0)                                   # Mischung der Initialisierung
digester.Q_substrates = [25, 0]                      # ab jetzt nur Mais
plant.step(dt=1.0)                                   # Zulauf ist reiner Mais
```

Nur ein ausdrücklich mit `digester.adm1.set_influent_dataframe(df)` gesetzter
Zulauf überschreibt die Mischung (gemessener Zulauf, feste Referenzmischung).
Die Zusammensetzung kommt dann aus diesem DataFrame und `Q_substrates` bestimmt
nur den Durchfluss, bis `digester.adm1.clear_influent_dataframe()` oder
`set_feedstock` aufgerufen wird.

Ein Fermenter ohne Feedstock lässt sich anlegen und initialisieren, aber nicht
simulieren; `step()` meldet dann klar:

```text
RuntimeError: ADM1 has no influent source: attach a Feedstock
(Digester.set_feedstock / PlantConfigurator.set_feedstock) or provide one
via set_influent_dataframe().
```

### Ausgaben

```python
outputs = digester.step(t, dt, inputs)
# Rückgabe:
{
    'Q_out': 25.0,              # Auslaufdurchfluss [m³/d]
    'state_out': [...],         # ADM1-Zustand für nächsten Fermenter
    'Q_gas': 1250.5,           # Trockenes Biogas [Nm³/d, 0 °C]
    'Q_ch4': 750.3,            # Methan [Nm³/d]
    'Q_co2': 475.2,            # CO2 [Nm³/d]
    'pH': 7.32,                # pH-Wert
    'VFA': 2.45,               # Flüchtige Fettsäuren [g/L]
    'TAC': 8.50,               # Gesamtalkalinität [g CaCO3/L]
    'TS': 9.8,                 # Trockensubstanz [% FM]
    'HRT': 42.0,               # Gefilterte Verweilzeit [d]
    'CH4_fraction': 0.60,      # Methananteil des Biogases [-]
    'TAN': 2.3,                # Gesamt-Ammoniumstickstoff [g N/L]
    'pressure_bar': 1.02       # Druck im Gasraum [bar]
}
```

Der Schritt liefert außerdem die Kenngrößen, die ein Betreiber aus
Laborberichten und der Anlagensteuerung kennt:

| Schlüssel | Einheit | Bedeutung |
|-----------|---------|-----------|
| `FOS_TAC` | – | `VFA / TAC`, das titrierte FOS/TAC-Verhältnis; NaN, wenn `TAC` es ist |
| `acetic_acid`, `propionic_acid`, `butyric_acid`, `valeric_acid` | g/L | Einzelsäuren als Säuremasse |
| `acetic_propionic_ratio` | mol/mol | Essigsäure zu Propionsäure; NaN ohne Propionsäure |
| `NH4_N`, `NH3_N` | mg N/L | Ammonium und freies Ammoniak; zusammen ergeben sie `TAN` |
| `OLR` | kg oTS/(m³·d) | Raumbelastung: oTS des frischen Substrats je `V_liq` |
| `CH4_yield` | Nm³ CH₄/t oTS | Methan je zugeführter oTS; NaN ohne Fütterung |
| `CH4_productivity` | Nm³ CH₄/(m³·d) | Methan je Flüssigvolumen |
| `X_acidogens`, `X_acetogens`, `X_methanogens` | kg CSB/m³ | Biomassegruppen (Zucker-, Aminosäure- und Fettsäureabbauer; C4- und Propionatabbauer; Acetat- und Wasserstoffverwerter) |
| `inhibition` | – | Dict der Hemmfaktoren, 1 = keine Hemmung |
| `P_reaction_heat` | kW | Bei der Umsetzung frei werdende Wärme, siehe [Heizsystem](energy.md#heizsystem) |
| `Q_liquid_in` | m³/d | Flüssigkeit aus anderen Behältern: Ablauf eines vorgeschalteten Fermenters und Rezirkulat |
| `Q_recirculation` | m³/d | Rezirkulierter Anteil von `Q_liquid_in` |
| `recirculation_ratio` | – | `Q_recirculation` je Volumen frischen Substrats; NaN ohne Fütterung |
| `substrate_quality_fed` | – | Qualität je Substrat-Slot bezogen auf die Analyse (1 = wie analysiert), aus einem Lager mit geführtem Bestand oder `set_substrate_quality` |
| `T_liquid_in`, `TS_liquid_in` | K, % FM | Temperatur und Trockensubstanz von `Q_liquid_in`; NaN, wenn unbekannt |

`OLR` und `CH4_yield` beziehen sich auf das frische Substrat, das diesem
Fermenter zugeführt wird. Flüssigkeit aus einem vorgeschalteten Fermenter
zählt nicht mit; ein Nachgärer ohne eigene Fütterung meldet deshalb
`OLR = 0` und keinen Ertrag. Beide sind NaN, wenn eine Zulauftabelle die
Substratzusammensetzung ersetzt.

Das Dict `inhibition` enthält das Produkt, mit dem jede Aufnahmerate
multipliziert wird (`I_su`, `I_aa`, `I_fa`, `I_c4`, `I_pro`, `I_ac`, `I_h2`),
und dessen Einzelterme: pH (`I_pH_aa`, `I_pH_ac`, `I_pH_h2`),
Stickstofflimitierung (`I_IN`), Wasserstoff (`I_h2_fa`, `I_h2_c4`,
`I_h2_pro`), freies Ammoniak (`I_nh3`, `I_nh3_pro`), undissoziierte Säuren
(`I_HAc`, `I_HPr`) und CO₂-Limitierung der Wasserstoffverwerter
(`I_co2_h2`). Dieselben Werte liefert, zusammen mit den 24 Prozessraten,
`digester.adm1.process_diagnostics(state)`.

### Erweiterte Verwendung

**Mehrere Fermenter in Reihe:**

```python
# Hydrolyse + Methanogenese
configurator.add_digester("hydro", V_liq=500, T_ad=318.15,
                         Q_substrates=[15, 10, 0, 0, 0, 0, 0, 0, 0, 0])
configurator.add_digester("main", V_liq=2000, T_ad=308.15,
                         Q_substrates=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
configurator.connect("hydro", "main", "liquid")
```

**Rezirkulation:**

```python
configurator.connect("fermenter", "post_digester", "liquid")

# 10 m³/d aus dem Nachgärer in den Fermenter zurückführen
configurator.add_recirculation("post_digester", "fermenter", flow_rate=10.0)

# Oder ein Anteil des Ablaufs, mit einer Pumpe, deren Strom mitgezählt wird
configurator.add_recirculation("post_digester", "fermenter", fraction=0.3,
                               pump_id="recirculation_pump", pressure_head=20.0)
```

Das Rezirkulat ist kein Substrat mit angenommenen Eigenschaften. Es ist die
Flüssigkeit des Behälters, aus dem es stammt, mit allen 37 Konzentrationen
des ADM1-Zustands: Biomasse, nicht abgebaute Feststoffe, Säuren, Ammonium
und Puffer. Der aufnehmende Fermenter mischt es im Verhältnis der Ströme in
seinen Zulauf.

- **Aufteilung:** Die Rezirkulation wird dem Ablauf zuerst entnommen; die übrigen Flüssigverbindungen der Quelle teilen sich den Rest. Eine Pumpe kann nicht mehr fördern, als die Quelle liefert.  
- **Reihenfolge im Kreis:** Die Anlage rechnet den Kreis in Fließrichtung und übergibt das Rezirkulat einen Simulationsschritt später. Bei Stundenschritten beträgt die Verzögerung eine Stunde.  
- **Durchsatz:** `Q_out` und `HRT` des aufnehmenden Fermenters enthalten das Rezirkulat. `HRT` ist damit die Zeit je Durchgang, nicht die Zeit des Substrats in der Anlage. `OLR` und `CH4_yield` beziehen sich weiter auf das frische Substrat.  
- **Wärme:** Rezirkulat aus einem kälteren Behälter muss aufgeheizt werden, siehe `Q_heat_inflow` im [Heizsystem](energy.md#heizsystem).  
- **Änderung im Lauf:** `flow_rate` und `split_fraction` der zurückgegebenen `Connection` dürfen zwischen den Schritten neu gesetzt werden.  

Nicht eingedicktes Rezirkulat hält keine Biomasse zurück: Es bringt die
Biomassekonzentration des Behälters mit, aus dem es stammt, und verkürzt die
Zeit je Durchgang. Mit einem [Separator](#separator) in der Rückleitung wird
nur das Presswasser zurückgeführt.

**Benutzerdefinierter Anfangszustand:**

```python
from pyadm1.core.adm1 import get_state_zero_from_csv

# 41 Werte: die 37 Zustände der Flüssigphase und die vier Drücke der Gasphase
state = get_state_zero_from_csv("data/initial_states/digester_initial8.csv")

configurator.add_digester("dig1", V_liq=2000, adm1_state=state)
```

### Kalibrierungsparameter

Der Fermenter unterstützt die Anwendung von Kalibrierungsparametern zur Modellanpassung:

```python
from pyadm1.components.biological import Digester

digester = Digester("dig1", feedstock, V_liq=2000)

# Kalibrierungsparameter anwenden
digester.apply_calibration_parameters({
    'k_dis': 0.55,      # Desintegrationsrate
    'Y_su': 0.105,      # Ertragskoeffizient für Zucker
    'k_hyd_ch': 11.0    # Hydrolyserate für Kohlenhydrate
})

# Aktuelle Parameter abrufen
params = digester.get_calibration_parameters()
print(params)

# Parameter löschen (zurück zu Standardwerten)
digester.clear_calibration_parameters()
```

## Separator

Fest-Flüssig-Trennung für Gärrestverarbeitung (Stub für zukünftige Implementierung).

```python
from pyadm1.components.biological import Separator

separator = Separator(
    component_id="sep1",
    separation_efficiency=0.95  # 95% Feststoffabtrennung
)
```

**Anwendung**: Modelliert mechanische (Schneckenpresse, Zentrifuge) oder Schwerkrafttrennung mit konfigurierbarer Trenneffizienz.

## Beispiel: Zweistufiges Vergärungssystem

```python
from pyadm1.configurator import BiogasPlant, PlantConfigurator
from pyadm1.substrates import Feedstock

# Setup
feedstock = Feedstock(feeding_freq=48)
plant = BiogasPlant("Zweistufige Anlage")
config = PlantConfigurator(plant, feedstock)

# Stufe 1: Thermophile Hydrolyse
hydro, _ = config.add_digester(
    "hydrolysis",
    V_liq=500,
    V_gas=75,
    T_ad=328.15,  # 55°C
    Q_substrates=[15, 10, 0, 0, 0, 0, 0, 0, 0, 0]
)

# Stufe 2: Mesophile Methanogenese
main, _ = config.add_digester(
    "methanogenesis",
    V_liq=2000,
    V_gas=300,
    T_ad=308.15,  # 35°C
    Q_substrates=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Nur Input aus Stufe 1
)

# Verbinde Fermenter
config.connect("hydrolysis", "methanogenesis", "liquid")

# Energiesystem
config.add_chp("chp1", P_el_nom=500)
config.add_heating("heat_hydro", target_temperature=328.15, heat_loss_coefficient=0.3)
config.add_heating("heat_main", target_temperature=308.15, heat_loss_coefficient=0.5)

# Auto-Verbindungen
config.auto_connect_digester_to_chp("hydrolysis", "chp1")
config.auto_connect_digester_to_chp("methanogenesis", "chp1")
config.auto_connect_chp_to_heating("chp1", "heat_hydro")
config.auto_connect_chp_to_heating("chp1", "heat_main")

# Simulieren
plant.initialize()
results = plant.simulate(duration=100, dt=1/24, save_interval=1.0)

# Ergebnisse analysieren
final = results[-1]
print(f"Hydrolyse-Biogas: {final['components']['hydrolysis']['Q_gas']:.1f} m³/d")
print(f"Haupt-Biogas: {final['components']['methanogenesis']['Q_gas']:.1f} m³/d")
print(f"Gesamt-Methan: {final['components']['hydrolysis']['Q_ch4'] + final['components']['methanogenesis']['Q_ch4']:.1f} m³/d")
print(f"pH Hydrolyse: {final['components']['hydrolysis']['pH']:.2f}")
print(f"pH Haupt: {final['components']['methanogenesis']['pH']:.2f}")
```

## Prozessüberwachung

### Wichtige Prozessindikatoren

```python
def monitor_digester_health(results, digester_id):
    """Überwache Fermentergesundheit anhand von Prozessindikatoren"""

    for result in results:
        digester_data = result['components'][digester_id]

        # pH-Wert prüfen
        pH = digester_data['pH']
        if pH < 6.8:
            print(f"Warnung: Niedriger pH ({pH:.2f}) - Übersäuerungsrisiko")
        elif pH > 8.0:
            print(f"Warnung: Hoher pH ({pH:.2f}) - Mögliche Ammoniakinhibition")

        # VFA/TAC-Verhältnis (NaN, wenn TAC nicht definiert ist)
        VFA_TAC = digester_data['FOS_TAC']

        if VFA_TAC > 0.4:
            print(f"Warnung: Hohes VFA/TAC-Verhältnis ({VFA_TAC:.2f}) - Prozessinstabilität")

        # Gasproduktion
        Q_gas = digester_data['Q_gas']
        if Q_gas < 500:  # Beispielschwelle
            print(f"Warnung: Niedrige Gasproduktion ({Q_gas:.1f} m³/d)")

monitor_digester_health(results, "methanogenesis")
```

### Optimale Betriebsbereiche

| Parameter | Optimal | Akzeptabel | Kritisch |
|-----------|---------|------------|----------|
| pH | 7.0-7.5 | 6.8-8.0 | <6.8 oder >8.0 |
| VFA [g/L] | 0.5-2.0 | 2.0-4.0 | >4.0 |
| VFA/TAC | 0.2-0.3 | 0.3-0.4 | >0.4 |
| TAC [g CaCO3/L] | 5.0-10.0 | 4.0-12.0 | <4.0 |
| Temp. mesophil [°C] | 35-38 | 32-40 | <30 oder >42 |
| Temp. thermophil [°C] | 52-55 | 48-58 | <45 oder >60 |

## Fehlerbehebung

### Niedriger pH-Wert

**Ursachen:**  
- Zu hohe organische Raumbelastung (OLR)  
- Unzureichende Pufferkapazität  
- Plötzliche Substratänderung  

**Lösungen:**

```python
# Reduziere organische Belastung
Q = [10, 8, 0, 0, 0, 0, 0, 0, 0, 0]  # Reduziert von [15, 10, ...]

# Oder füge Kalkpuffer hinzu
Q = [15, 10, 0, 0, 0, 0, 0, 1, 0, 0]  # 1 m³/d Kalk
```

### Schaumbildung

**Ursachen:**  
- Zu hoher Proteingehalt im Substrat  
- Plötzliche pH-Änderungen  
- Hohe VFA-Konzentrationen  

**Lösungen:**  
- Reduziere proteinreiche Substrate  
- Stabilisiere pH-Wert durch Pufferung  
- Implementiere Anti-Schaum-Maßnahmen  

### Geringe Gasproduktion

**Ursachen:**  
- Niedrige organische Belastung  
- Substrat niedriger Qualität  
- Inhibition (NH3, H2S, Schwermetalle)  
- Zu kurze Verweilzeit  

**Diagnose:**

```python
def diagnose_low_gas_production(digester_outputs):
    """Diagnostiziere Ursachen für niedrige Gasproduktion"""

    Q_gas = digester_outputs['Q_gas']
    Q_in = sum(Q_substrates)  # Gesamter Input

    # Spezifische Gasproduktion
    specific_gas = Q_gas / Q_in if Q_in > 0 else 0

    if specific_gas < 0.5:  # m³ Biogas / m³ Input
        print("Niedrige spezifische Gasausbeute - mögliche Ursachen:")
        print("- Substrat niedriger Qualität")
        print("- Inhibition")
        print("- Prozessinstabilität")

    # Prüfe Methangehalt
    CH4_content = digester_outputs['Q_ch4'] / Q_gas if Q_gas > 0 else 0

    if CH4_content < 0.55:
        print(f"Niedriger Methangehalt ({CH4_content:.1%}) - mögliche Lufteinträge oder CO2-Stripping")

diagnose_low_gas_production(digester.outputs_data)
```

## Best Practices

1. **Starten Sie mit realistischen Betriebsparametern**  
   - Nutze typische HRT-Werte (30-40 Tage)  
   - Beginne mit moderater OLR (2-4 kg VS/m³/d)  

2. **Überwache kritische Parameter**  
   - pH-Wert sollte stabil sein (±0.2)  
   - VFA/TAC-Verhältnis < 0.4  
   - Methangehalt > 55%  

3. **Implementiere Puffersysteme**  
   - Füge Kalk oder andere Puffer bei niedrigem pH hinzu  
   - Halte TAC > 4 g CaCO3/L  

4. **Nutze zweistufige Systeme für schwierige Substrate**  
   - Thermophile Hydrolyse für faserreiche Substrate  
   - Mesophile Methanogenese für stabile Gasproduktion  

5. **Kalibriere das Modell mit realen Daten**  
   - Nutze Kalibrierungsparameter für genauere Vorhersagen  
   - Validiere mit Betriebsdaten  

## Nächste Schritte

- [Energiekomponenten](energy.md): BHKW und Wärmesysteme  
- [Mechanische Komponenten](mechanical.md): Pumpen und Rührwerke  
- [Fütterungskomponenten](feeding.md): Lagerung und Dosierung  
- [API-Referenz](../../api/biological.md): Detaillierte Klassendokumentation  
