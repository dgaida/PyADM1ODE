# Mechanische Komponenten

Mechanische Anlagenkomponenten für Materialhandhabung und Prozesssteuerung.

## Pump

Pumpen für Substratförderung, Rezirkulation und Gärrestverarbeitung in Biogasanlagen.

### Parameter

```python
from pyadm1.components.mechanical import Pump

pump = Pump(
    component_id="pump1",
    pump_type="progressive_cavity",  # oder "centrifugal", "piston"
    Q_nom=15.0,                      # Nenn-Durchflussrate [m³/d]
    pressure_head=50.0,              # Auslegungsdruck [m]
    efficiency=None,                 # Auto-berechnet wenn None
    motor_efficiency=0.90,           # Motorwirkungsgrad (0-1)
    fluid_density=1020.0,            # Fluiddichte [kg/m³]
    speed_control=True,              # Frequenzumrichter
    name="Förderpumpe",
    pipe_length=None,                # Leitung hinter der Pumpe [m]; None = kein Reibungsterm
    pipe_diameter=0.1,               # Innendurchmesser der Leitung [m]
    pipe_roughness=0.1,              # Rohrrauheit [mm]
    fluid_ts=6.0,                    # TS-Gehalt [% FM], wenn der Schritt keinen bekommt
)
```

### Pumpentypen-Vergleich

| Typ | Beste Anwendung | Wirkungsgrad | Vorteile | Nachteile |
|------|-----------------|------------|------------|---------------|
| **Kreiselpumpe** | Niederviskose Flüssigkeiten | 65-75% | • Hohe Durchflussraten<br>• Robust<br>• Wartungsarm | • Nicht selbstansaugend<br>• Schlecht bei hoher Viskosität<br>• Wirkungsgrad sinkt bei Feststoffen |
| **Exzenterschneckenpumpe** | Viskose Schlämme | 50-70% | • Handhabt hohe Feststoffgehalte<br>• Selbstansaugend<br>• Schonende Förderung | • Niedrigerer Wirkungsgrad<br>• Höherer Wartungsaufwand<br>• Drehzahlabhängiger Druck |
| **Kolbenpumpe** | Hochdruckanwendungen | 70-85% | • Hohe Druckfähigkeit<br>• Präzise Durchflusskontrolle<br>• Guter Wirkungsgrad | • Höhere Kosten<br>• Komplexer<br>• Empfindlich gegen Feststoffe |

### Dimensionierungsrichtlinien

**Durchflussraten-Auswahl:**

| Anlagengröße | Substratfütterung [m³/d] | Pumpe Q_nom [m³/h] | Typischer Druck [m] |
|------------|----------------------|-------------------|---------------------|
| Klein | 10-25 | 5-15 | 30-50 |
| Mittel | 25-75 | 15-40 | 40-60 |
| Groß | 75-200 | 40-100 | 50-80 |

**Druckhöhen-Überlegungen:**

```python
# Berechne erforderliche Druckhöhe
H_static = 5.0      # Vertikaler Hub [m]
H_friction = 8.0    # Rohrreibungsverluste [m]
H_process = 2.0     # Prozessdruck [m]
H_safety = 1.2      # Sicherheitsfaktor

H_required = (H_static + H_friction + H_process) * H_safety
# = 18.0 m

pump = Pump("pump1", Q_nom=15, pressure_head=H_required)
```

### Ausgaben

```python
{
    'P_consumed': 8.5,           # Leistungsaufnahme [kW]
    'Q_actual': 10.0,            # Tatsächliche Durchflussrate [m³/d]
    'is_running': True,          # Betriebszustand
    'efficiency': 0.68,          # Aktueller Wirkungsgrad
    'pressure_actual': 48.5,     # Tatsächlicher Druck [m]
    'speed_fraction': 1.0,       # Drehzahl (0-1)
    'specific_energy': 0.85,     # Energie pro Volumen [kWh/m³]
    'pressure_friction': 3.8,    # Reibungshöhe der Leitung [m]; 0 ohne Leitung
    'pressure_total': 8.8        # Förderhöhe, mit der die Leistung gerechnet wird [m]
}
```

Mit einer Leitung enthalten die Ausgaben zusätzlich `pipe_velocity` [m/s],
`pipe_reynolds`, `pipe_friction_factor`, `fluid_viscosity` [Pa·s] und
`fluid_ts` [% FM].

### Verwendungsbeispiel

```python
# Exzenterschneckenpumpe für Substratförderung
pump = Pump(
    component_id="feed_pump",
    pump_type="progressive_cavity",
    Q_nom=15.0,
    pressure_head=50.0,
    speed_control=True
)

pump.initialize()

# Betrieb bei 80% Kapazität
result = pump.step(
    t=0,
    dt=1/24,
    inputs={
        'Q_setpoint': 12.0,
        'enable_pump': True,
        'fluid_density': 1020,
        'pressure_head': 50
    }
)

print(f"Leistung: {result['P_consumed']:.1f} kW")
print(f"Durchfluss: {result['Q_actual']:.1f} m³/h")
print(f"Wirkungsgrad: {result['efficiency']:.1%}")
```

### Leistungsaufnahme

Pumpen berechnen Leistung basierend auf hydraulischer Formel:

```text
P_hydraulic = ρ × g × Q × H / 1000  [kW]
P_shaft = P_hydraulic / η_pump
P_electrical = P_shaft / η_motor
```

Wobei:  
- ρ = Fluiddichte [kg/m³]  
- g = 9.81 m/s²  
- Q = Durchflussrate [m³/s]  
- H = Druckhöhe [m]  
- η = Wirkungsgrad  

**Typische Leistungsaufnahme:**

| Durchfluss [m³/h] | Druckhöhe [m] | Pumpentyp | Leistung [kW] |
|-------------|----------|-----------|------------|
| 10 | 30 | Kreiselpumpe | 2.5 |
| 10 | 50 | Exzenterschnecke | 4.5 |
| 15 | 50 | Exzenterschnecke | 6.8 |
| 20 | 60 | Kolbenpumpe | 10.5 |

### Rohrreibung

Ohne Leitungsdaten ist `pressure_head` die gesamte Förderhöhe. Mit
`pipe_length` wird die Reibung der Leitung hinter der Pumpe in jedem Schritt
berechnet und addiert; `pressure_head` ist dann die Förderhöhe neben der
Reibung (Hubhöhe, Gegendruck):

```python
pump = Pump(
    "transfer_pump",
    Q_nom=720.0,              # 30 m³/h
    pressure_head=5.0,        # Hubhöhe [m]
    speed_control=False,      # läuft einen Teil der Zeit mit Nennstrom
    pipe_length=80.0,         # [m]
    pipe_diameter=0.1,        # Innendurchmesser [m]
    pipe_roughness=0.1,       # [mm]; 0,05 neuer Stahl, 0,1-0,2 gebrauchter Stahl, 0,01 Kunststoff
)
```

```text
H_gesamt   = pressure_head + H_Reibung
H_Reibung  = λ · L/d · v² / (2 g)                     (Darcy-Weisbach)
λ = 64 / Re                                           (Re < 2300)
λ = 0,25 / log10(k/(3,7 d) + 5,74 / Re^0,9)²          (Swamee & Jain 1976)
Re = ρ · v · d / η,   η = K · ((3n+1)/(4n))ⁿ · (8v/d)ⁿ⁻¹   (Metzner & Reed 1955)
```

Die Flüssigkeit ist ein scherverdünnendes Potenzgesetz-Fluid, dessen Konsistenz
`K` mit dem TS-Gehalt steigt und dessen Fließindex `n` fällt, siehe
[Scherabhängige Viskosität](#scherabhangige-viskositat). Der TS-Gehalt kommt in
dieser Reihenfolge aus: einem Eingang `TS` (z. B. dem `TS`, den ein Fermenter
ausgibt), dem Zustand des Stroms auf einer Flüssigverbindung, dem Parameter
`fluid_ts` (Standard 6 %). Die Temperatur kommt aus dem Strom oder aus
`fluid_temperature`.

Für die Pumpe oben mit Flüssigkeit bei 40 °C:

| TS [% FM] | Reynolds | Reibungshöhe [m] | Gesamthöhe [m] |
|-----------|----------|------------------|----------------|
| 6         | 2084     | 1,4              | 6,4            |
| 9         | 774      | 3,8              | 8,8            |
| 12        | 269      | 10,9             | 15,9           |

- **Strom in der Leitung.** Eine drehzahlgeregelte Pumpe fördert ihren Strom  
  durchgehend, die Geschwindigkeit folgt also dem Tagesstrom. Eine Pumpe mit
  fester Drehzahl fördert einen Teil der Zeit ihren Nennstrom und erfährt die
  Reibung dieses Stroms.  
- **Turbulente Strömung.** Die newtonsche Rohrreibungszahl wird mit der  
  verallgemeinerten Reynolds-Zahl verwendet. Das liegt auf der sicheren Seite:
  Ein scherverdünnendes Fluid hat bei gleicher Reynolds-Zahl weniger Reibung.  
- **Grenzen.** Bögen, Armaturen und eine Fließgrenze sind nicht abgebildet;  
  dickes Material oberhalb von etwa 12 % TS liegt damit außerhalb des Bereichs.

## Mixer

Rührwerke und Agitatoren zur Aufrechterhaltung der Homogenität in anaeroben Fermentern.

### Parameter

```python
from pyadm1.components.mechanical import Mixer

mixer = Mixer(
    component_id="mix1",
    mixer_type="propeller",          # oder "paddle", "jet"
    tank_volume=2000.0,              # Tankvolumen [m³]
    tank_diameter=None,              # Auto-berechnet wenn None
    mixing_intensity="medium",       # "low", "medium", "high"
    power_installed=None,            # Auto-berechnet wenn None
    intermittent=True,               # Intermittierender Betrieb
    on_time_fraction=0.25,           # 25% Einschaltzeit
    name="Hauptrührwerk"
)
```

### Kopplung an einen Fermenter

`PlantConfigurator.add_mixer` baut ein Rührwerk in einen Fermenter ein und
übernimmt dessen Behältergeometrie, statt sie ein zweites Mal zu schätzen:

```python
configurator.add_digester("main_digester", V_liq=3000.0, V_gas=175.0, diameter=20.0)
mixer = configurator.add_mixer("mixer_main", "main_digester", mixer_type="propeller",
                               power_installed=15.0)
# tank_volume = V_liq, tank_diameter = digester.diameter,
# tank_height = digester.liquid_height
```

Ein einzeln erzeugtes Rührwerk nimmt einen hohen Behälter an (`H = 1.5 * D`);
für 3000 m³ sind das 13,7 m Durchmesser, wo ein realer landwirtschaftlicher
Fermenter etwa 20 m hat.

Beide sind verbunden, das Rührwerk liest also in jedem Schritt `T_digester` und
`TS` des Fermenters und aktualisiert seine scheinbare Viskosität:

```text
μ = fluid_viscosity · exp(Ea/R · (1/T − 1/T₀)) · exp(b · (TS − ts_reference))
```

| Parameter                  | Standard | Bedeutung                                                     |
|----------------------------|----------|---------------------------------------------------------------|
| `fluid_density`            | 1020     | Fluiddichte [kg/m³]                                           |
| `fluid_viscosity`          | 0.050    | Scheinbare Viskosität [Pa·s] bei 35 °C und `ts_reference`     |
| `ts_reference`             | 6.0      | TS-Gehalt [% FM], bei dem `fluid_viscosity` gilt              |
| `viscosity_ts_coefficient` | 0.5      | TS-Empfindlichkeit `b` [1/% TS]; `0` schaltet die Kopplung ab |

!!! warning "TS-Empfindlichkeit kalibrieren"
    Der Standardwert `b = 0.5` ist ein Größenordnungswert für Gärsubstrat, kein
    angepasster Wert. Die Rheologie unterscheidet sich stark zwischen
    Substraten; kalibriere ihn gegen gemessene Viskosität oder gemessene
    Rührwerksleistung. Ein Step-Eingang `fluid_viscosity` überschreibt das
    Modell für diesen Schritt.

### Scherabhängige Viskosität

Fermenterinhalt ist scherverdünnend: Je schneller er geschert wird, desto
dünner ist er. `viscosity_model="power_law"` ersetzt die eine Viskosität oben
durch ein Potenzgesetz-Fluid, das bei der Scherrate des Rührorgans ausgewertet
wird (Metzner & Otto 1957):

```python
mixer = Mixer("mix1", tank_volume=2000, viscosity_model="power_law", shear_constant=11.0)
```

```text
η = a_T · K · (k_s · N)ⁿ⁻¹
K = 0,05 · exp(0,45 · TS)   [Pa·sⁿ]      Konsistenzfaktor
n = 0,67 · exp(−0,07 · TS)  [-]          Fließindex
a_T = 1,3 · exp(−0,014 · T) [-]          T in °C
```

`N` ist die Drehzahl [1/s], `k_s` die Metzner-Otto-Konstante des Rührorgans
(etwa 10 bis 13). TS und Temperatur kommen vom Fermenter; bis er sie meldet,
rechnet das Rührwerk mit `ts_reference`. `fluid_viscosity` und
`viscosity_ts_coefficient` werden in diesem Modell nicht verwendet.

Scheinbare Viskosität bei 8 % TS und 40 °C:

| Scherrate [1/s]   | 1    | 10   | 55   | 100   | 1000  |
|-------------------|------|------|------|-------|-------|
| Viskosität [Pa·s] | 1,36 | 0,33 | 0,11 | 0,079 | 0,019 |

- **Halbe Drehzahl** trifft deshalb auf dickeren Inhalt, was das newtonsche  
  Modell nicht zeigt.  
- **Wirkung auf die Leistung.** Die Viskosität ändert die Leistung nur im  
  Übergangsbereich (Reynolds-Zahl unter 10 000). Ein großer, langsamer
  Propeller in einem typischen Fermenter ist turbulent und in beiden Modellen
  an seiner installierten Leistung; kleine, schnelle Tauchmotorrührwerke und
  dicker Inhalt sind die Fälle, in denen sich die Modelle unterscheiden.  
- **Koeffizienten.** `K`, `n` und `a_T` sind die Korrelationen der  
  Biogas-Toolbox von Gaida. Es sind typische Werte; echter Fermenterinhalt
  unterscheidet sich bei gleichem TS je nach Substrat um eine Größenordnung.
  Eigene Werte gehen als
  `rheology={"k_ref": ..., "k_ts": ..., "n_ref": ..., "n_ts": ...}` ein.  
- **Unter 3 % TS** wird die Viskosität zu Wasser hin interpoliert, eine  
  Stetigkeitsannahme des Modells; eine Fließgrenze ist nicht abgebildet.

Der Standard bleibt `viscosity_model="newtonian"`.

### Rührwerkstypen

| Typ | Strömungsmuster | Beste Anwendung | Leistungsfaktor | Typische Drehzahl [rpm] |
|------|--------------|----------|--------------|-------------------|
| **Propeller** | Axial | Große Tanks, flüssige Substrate | 1.0× | 40-100 |
| **Paddelrührwerk** | Radial | Hohe Feststoffe, faseriges Material | 1.2× | 20-60 |
| **Strahlmischer** | Hydraulisch | Rezirkulationsmischung | 1.5× | N/A (Pumpe) |

### Mischintensität

| Intensität | Spezifische Leistung [W/m³] | Mischzeit [min] | Anwendung |
|-----------|----------------------|-------------------|-------------|
| **Niedrig** | 3 | 15-30 | Flüssige Gülle, niedrige Feststoffe |
| **Mittel** | 5 | 8-15 | Standardbetrieb, Energiepflanzen |
| **Hoch** | 8 | 3-8 | Hohe Feststoffe, faserreiche Substrate |

### Dimensionierungsbeispiel

```python
# Für 2000 m³ Fermenter mit mittlerer Intensität
tank_volume = 2000  # m³
specific_power = 5  # W/m³ für mittlere Intensität

P_required = (tank_volume * specific_power) / 1000  # kW
P_required *= 1.2  # Sicherheitsfaktor für faserreiches Material
# = 12 kW

mixer = Mixer(
    "mix1",
    tank_volume=2000,
    mixing_intensity="medium",
    power_installed=15  # Auf Standardgröße aufrunden
)
```

### Ausgaben

```python
{
    'P_consumed': 3.1,           # Mittlere Leistung über diesen Schritt [kW]
    'P_running': 12.5,           # Leistung, während das Rührwerk läuft [kW]
    'P_average': 3.1,            # Langzeitmittel [kW]
    'P_dissipated': 2.8,         # Wellenleistung, endet als Wärme im Behälter [kW]
    'is_running': True,          # Lief in diesem Schritt
    'mixing_quality': 0.85,      # Qualitätsindex (0-1)
    'reynolds_number': 15000,    # Strömungsregime-Indikator
    'power_number': 0.32,        # Dimensionslose Leistungszahl
    'mixing_time': 8.5,          # Zeit bis Homogenität [min]
    'shear_rate': 45.2,          # Durchschn. Scherrate [1/s]
    'fluid_viscosity': 0.05,     # Viskosität, mit der die Leistung gerechnet wird [Pa·s]
    'impeller_shear_rate': 13.0, # Scherrate am Rührorgan [1/s]
    'specific_power': 6.25,      # Leistungsdichte [kW/m³]
    'tip_speed': 2.8             # Rührblatt-Spitzengeschwindigkeit [m/s]
}
```

### Verwendungsbeispiel

```python
# Propellerrührwerk mittlerer Intensität
mixer = Mixer(
    component_id="mix1",
    mixer_type="propeller",
    tank_volume=2000,
    mixing_intensity="medium",
    intermittent=True,
    on_time_fraction=0.25  # 6 Stunden pro Tag
)

mixer.initialize()

result = mixer.step(
    t=0,
    dt=1/24,
    inputs={
        'enable_mixing': True,
        'speed_setpoint': 1.0,
        'fluid_viscosity': 0.05  # Pa·s
    }
)

print(f"Leistung: {result['P_consumed']:.1f} kW")
print(f"Durchschn. Leistung: {result['P_average']:.1f} kW")
print(f"Mischqualität: {result['mixing_quality']:.2f}")
print(f"Mischzeit: {result['mixing_time']:.1f} min")
```

### Intermittierender Betrieb

Intermittierende Mischung reduziert Energieverbrauch:

```python
# Vergleich kontinuierlich vs. intermittierend
# Kontinuierlich: 15 kW × 24 h = 360 kWh/Tag
# Intermittierend (25%): 15 kW × 6 h = 90 kWh/Tag
# Einsparung: 270 kWh/Tag (75%)

mixer_continuous = Mixer(
    "mix_cont",
    tank_volume=2000,
    intermittent=False
)

mixer_intermittent = Mixer(
    "mix_int",
    tank_volume=2000,
    intermittent=True,
    on_time_fraction=0.25
)

# Beide erreichen ähnliche Mischqualität
```

**Empfohlene Einschaltzeiten:**

| Substrattyp | Einschaltzeit | Gesamtstunden/Tag | Energieeinsparung |
|----------------|---------|-----------------|----------------|
| Flüssige Gülle | 15-20% | 3.6-4.8 h | 80-85% |
| Energiepflanzen | 20-30% | 4.8-7.2 h | 70-80% |
| Hohe Feststoffe | 25-35% | 6.0-8.4 h | 65-75% |
| Faserreiches Material | 30-40% | 7.2-9.6 h | 60-70% |

### Mischleistungsberechnung

Rührwerke berechnen Leistung basierend auf Leistungszahl-Korrelation:

```python
# Mechanische Leistung aus Leistungszahl-Korrelation
# P = Np * ρ * N³ * D⁵

N = operating_speed / 60.0  # Hz (Umdrehungen/s)
D = impeller_diameter       # m

P_mech = power_number * fluid_density * N**3 * D**5 / 1000.0  # kW

# Berücksichtige Motorwirkungsgrad (typisch 85-95%)
motor_efficiency = 0.90
P_electrical = P_mech / motor_efficiency

# Limitiere auf installierte Leistung
P_actual = min(P_electrical, power_installed)
```

**Reynolds-Zahl für Mischen:**

```text
Re = ρ * N * D² / μ

wobei:
- ρ = Fluiddichte [kg/m³]  
- N = Drehzahl [Hz]  
- D = Rührblattdurchmesser [m]  
- μ = Viskosität [Pa·s]  
```

**Leistungszahl (abhängig von Rührwerkstyp und Reynolds-Zahl):**

- **Propeller:**  
  - Laminar (Re < 100): Np = 14.0 * Re^(-0.67)  
  - Übergang (100 < Re < 10000): Np = 1.2 * Re^(-0.15)  
  - Turbulent (Re > 10000): Np = 0.32  

- **Paddelrührwerk:**  
  - Laminar (Re < 10): Np = 300.0 / Re  
  - Übergang (10 < Re < 10000): Np = 8.0 * Re^(-0.25)  
  - Turbulent (Re > 10000): Np = 5.0  

### Mischzeit-Schätzung

Basierend auf Nienow-Korrelation:

```text
θ_mix = C * (D_T/D)^α * (H/D_T)^β / N

wobei:
- C, α, β = konstanten abhängig vom Rührwerkstyp  
- D_T = Tankdurchmesser [m]  
- D = Rührblattdurchmesser [m]  
- H = Tankhöhe [m]  
- N = Drehzahl [Hz]  
```

**Typische Konstanten:**

| Rührwerkstyp | C | α | β |
|---------|---|-----|-----|
| Propeller | 5.3 | 2.0 | 0.5 |
| Paddelrührwerk | 6.5 | 2.5 | 0.7 |
| Strahlmischer | 4.0 | 1.5 | 0.3 |

## Integrationsbeispiel

### Komplette Pumpen- und Mischkette

```python
from pyadm1.configurator import BiogasPlant, PlantConfigurator
from pyadm1.components.mechanical import Pump, Mixer
from pyadm1.substrates import Feedstock

# Setup
feedstock = Feedstock(feeding_freq=48)
plant = BiogasPlant("Mechanische Systemanlage")
config = PlantConfigurator(plant, feedstock)

# 1. Substratförderungspumpe
feed_pump = Pump(
    "feed_pump",
    pump_type="progressive_cavity",
    Q_nom=15.0,
    pressure_head=50.0,
    speed_control=True
)
plant.add_component(feed_pump)

# 2. Fermenter
digester, _ = config.add_digester(
    "main_digester",
    V_liq=2000,
    Q_substrates=[15, 10, 0, 0, 0, 0, 0, 0, 0, 0]
)

# 3. Hauptrührwerk
main_mixer = Mixer(
    "main_mixer",
    mixer_type="propeller",
    tank_volume=2000,
    mixing_intensity="medium",
    intermittent=True,
    on_time_fraction=0.25
)
plant.add_component(main_mixer)

# 4. Rezirkulationspumpe
recirc_pump = Pump(
    "recirc_pump",
    pump_type="centrifugal",
    Q_nom=50.0,  # Höherer Durchfluss für Rezirkulation
    pressure_head=10.0,  # Niedrigerer Druck
    speed_control=True
)
plant.add_component(recirc_pump)

# 5. Gärrestpumpe
digestate_pump = Pump(
    "digestate_pump",
    pump_type="progressive_cavity",
    Q_nom=20.0,
    pressure_head=30.0
)
plant.add_component(digestate_pump)

# Energiesystem
config.add_chp("chp1", P_el_nom=500)
config.add_heating("heat1", target_temperature=308.15)

# Verbindungen
config.connect("feed_pump", "main_digester", "liquid")
config.auto_connect_digester_to_chp("main_digester", "chp1")
config.auto_connect_chp_to_heating("chp1", "heat1")

# Simulieren
plant.initialize()
results = plant.simulate(duration=30, dt=1/24, save_interval=1.0)

# Mechanische Energieanalyse
def mechanical_energy_analysis(plant, results):
    """Analysiere mechanischen Energieverbrauch"""
    final = results[-1]
    comp = final['components']

    # Pumpenenergie (kumuliert, im Zustand der Komponente geführt)
    feed_pump_energy = plant.components['feed_pump'].state['energy_consumed']
    recirc_pump_energy = plant.components['recirc_pump'].state['energy_consumed']
    digestate_pump_energy = plant.components['digestate_pump'].state['energy_consumed']
    total_pump_energy = feed_pump_energy + recirc_pump_energy + digestate_pump_energy

    # Rührwerkenergie
    mixer_energy = plant.components['main_mixer'].state['energy_consumed']

    # Gesamtmechanische Energie
    total_mech_energy = total_pump_energy + mixer_energy

    # BHKW-Produktion
    chp_energy = comp['chp1']['P_el'] * 30 * 24  # kWh

    # Parasitäre Last
    parasitic_fraction = total_mech_energy / chp_energy if chp_energy > 0 else 0

    return {
        'feed_pump': feed_pump_energy,
        'recirc_pump': recirc_pump_energy,
        'digestate_pump': digestate_pump_energy,
        'total_pump': total_pump_energy,
        'mixer': mixer_energy,
        'total_mechanical': total_mech_energy,
        'chp_production': chp_energy,
        'parasitic_fraction': parasitic_fraction,
        'net_energy': chp_energy - total_mech_energy
    }

analysis = mechanical_energy_analysis(plant, results)
print("\nMechanische Energieanalyse:")
print(f"Förderpumpe: {analysis['feed_pump']:.0f} kWh")
print(f"Rezirkulationspumpe: {analysis['recirc_pump']:.0f} kWh")
print(f"Gärrestpumpe: {analysis['digestate_pump']:.0f} kWh")
print(f"Gesamt Pumpen: {analysis['total_pump']:.0f} kWh")
print(f"Rührwerk: {analysis['mixer']:.0f} kWh")
print(f"Gesamt mechanisch: {analysis['total_mechanical']:.0f} kWh")
print(f"Parasitäre Last: {analysis['parasitic_fraction']:.1%}")
print(f"Nettoenergieproduktion: {analysis['net_energy']:.0f} kWh")
```

## Optimierungsstrategien

### 1. Pumpenoptimierung

```python
def optimize_pump_sizing(Q_required, H_required, pump_type="progressive_cavity"):
    """Optimiere Pumpendimensionierung für Effizienz"""

    # Dimensioniere für 80-90% Nennlast (höchster Wirkungsgrad)
    Q_nom = Q_required / 0.85

    # Füge Sicherheitsmarge für Druckhöhe hinzu
    H_nom = H_required * 1.2

    pump = Pump(
        "optimized_pump",
        pump_type=pump_type,
        Q_nom=Q_nom,
        pressure_head=H_nom,
        speed_control=True  # FU für Teillastoptimierung
    )

    return pump

# Beispiel: 12 m³/h erforderlich bei 40 m Druckhöhe
optimized = optimize_pump_sizing(12.0, 40.0)
print(f"Optimierte Pumpengröße: {optimized.Q_nom:.1f} m³/h")
```

### 2. Mischoptimierung

```python
def optimize_mixing_strategy(substrate_type, tank_volume):
    """Wähle optimale Mischstrategie basierend auf Substrat"""

    strategies = {
        'liquid_manure': {
            'intensity': 'low',
            'on_time_fraction': 0.20,
            'mixer_type': 'propeller'
        },
        'energy_crops': {
            'intensity': 'medium',
            'on_time_fraction': 0.25,
            'mixer_type': 'propeller'
        },
        'high_solids': {
            'intensity': 'medium',
            'on_time_fraction': 0.30,
            'mixer_type': 'paddle'
        },
        'fibrous': {
            'intensity': 'high',
            'on_time_fraction': 0.35,
            'mixer_type': 'paddle'
        }
    }

    strategy = strategies.get(substrate_type, strategies['energy_crops'])

    mixer = Mixer(
        "optimized_mixer",
        mixer_type=strategy['mixer_type'],
        tank_volume=tank_volume,
        mixing_intensity=strategy['intensity'],
        intermittent=True,
        on_time_fraction=strategy['on_time_fraction']
    )

    return mixer, strategy

# Beispiel: Faserreiche Substrate
mixer, strategy = optimize_mixing_strategy('fibrous', 2000)
print(f"Optimierte Mischstrategie:")
print(f"- Typ: {strategy['mixer_type']}")
print(f"- Intensität: {strategy['intensity']}")
print(f"- Einschaltzeit: {strategy['on_time_fraction']:.0%}")
```

### 3. Energieminimierung

```python
def minimize_mechanical_energy(plant_config):
    """Strategien zur Minimierung mechanischer Energie"""

    strategies = []

    # 1. Nutze intermittierend Mischen
    strategies.append({
        'name': 'Intermittierendes Mischen',
        'saving': 0.70,  # 70% Einsparung
        'implementation': 'on_time_fraction=0.25'
    })

    # 2. Frequenzumrichter für Pumpen
    strategies.append({
        'name': 'FU für Teillastbetrieb',
        'saving': 0.30,  # 30% Einsparung bei Teillast
        'implementation': 'speed_control=True'
    })

    # 3. Richtige Dimensionierung
    strategies.append({
        'name': 'Optimale Dimensionierung',
        'saving': 0.15,  # 15% durch Wirkungsgradoptimierung
        'implementation': 'Q_nom = Q_required / 0.85'
    })

    # 4. Niedrigere Mischintensität wo möglich
    strategies.append({
        'name': 'Angepasste Mischintensität',
        'saving': 0.40,  # 40% durch niedrigere Intensität
        'implementation': 'mixing_intensity="low" für Flüssigsubstrate'
    })

    total_potential = sum(s['saving'] for s in strategies)

    print("Energieminimierungsstrategien:")
    for s in strategies:
        print(f"- {s['name']}: {s['saving']:.0%} Einsparung")
        print(f"  Umsetzung: {s['implementation']}")

    return strategies

strategies = minimize_mechanical_energy({})
```

## Fehlerbehebung

### Problem: Pumpe liefert unzureichenden Durchfluss

**Diagnose:**

```python
pump_result = pump.step(0, 1/24, {'Q_setpoint': 15, 'enable_pump': True})

if pump_result['Q_actual'] < 0.8 * pump_result.get('Q_setpoint', 15):
    print("Niedriger Pumpendurchfluss - prüfe:")
    print(f"- Aktuelle Effizienz: {pump_result['efficiency']:.1%}")
    print(f"- Druckhöhe: {pump_result['pressure_actual']:.1f} m")
    print(f"- Ist Pumpe richtig dimensioniert für Anwendung?")

    # Prüfe ob Überlast
    if pump.speed_fraction > 1.0:
        print("- WARNUNG: Pumpe überlastet!")
```

**Lösungen:**  
- Erhöhe Pumpengröße wenn konsistent überlastet  
- Reduziere Reibungsverluste in Rohrleitungen  
- Prüfe auf Blockaden oder Verschleiß  

### Problem: Rührwerk verbraucht zu viel Energie

**Diagnose:**

```python
mixer_result = mixer.step(0, 1/24, {})

specific_power = mixer_result['P_consumed'] / mixer.tank_volume  # kW/m³

if specific_power > 6.0:  # Obergrenze für mittlere Intensität
    print(f"Hohe spezifische Leistung: {specific_power:.1f} W/m³")
    print("Optimierungsoptionen:")

    if not mixer.intermittent:
        print("- Aktiviere intermittierenden Betrieb (70% Einsparung)")

    if mixer.mixing_intensity == "high":
        print("- Reduziere auf mittlere Intensität wenn möglich")
```

**Lösungen:**

```python
# Implementiere intermittierenden Betrieb
mixer_optimized = Mixer(
    "mix1",
    tank_volume=mixer.tank_volume,
    mixing_intensity="medium",
    intermittent=True,
    on_time_fraction=0.25  # 75% Energieeinsparung
)
```

### Problem: Schlechte Mischqualität

**Diagnose:**

```python
if mixer_result['mixing_quality'] < 0.7:
    print(f"Niedrige Mischqualität: {mixer_result['mixing_quality']:.2f}")
    print(f"Mischzeit: {mixer_result['mixing_time']:.1f} min")
    print(f"Reynolds-Zahl: {mixer_result['reynolds_number']:.0f}")

    if mixer_result['reynolds_number'] < 1000:
        print("- Laminare Strömung - erhöhe Drehzahl oder Rührblattgröße")

    if mixer_result['mixing_time'] > 30:
        print("- Lange Mischzeit - erhöhe Intensität oder Einschaltzeit")
```

**Lösungen:**  
- Erhöhe Mischintensität für schwierige Substrate  
- Verlängere Einschaltzeit bei intermittierendem Betrieb  
- Erwäge größeres Rührblatt oder höhere Drehzahl  

## Best Practices

1. **Pumpen für optimalen Wirkungsgrad dimensionieren**  
   - Betreibe bei 80-90% Nennlast  
   - Nutze FU für variable Lastanforderungen  

2. **Implementiere intermittierendes Mischen**  
   - 25% Einschaltzeit für die meisten Anwendungen  
   - Passe an Substrattyp an  

3. **Regelmäßige Wartung**  
   - Überwache Pumpenwirkungsgrad über Zeit  
   - Prüfe Rührwerkverschleiß  

4. **Optimiere Systemdesign**  
   - Minimiere Rohrleitungsverlu ste  
   - Richtige Pumpenplatzierung  

5. **Überwache Energieverbrauch**  
   - Verfolge parasitäre Last  
   - Ziel: <10% der BHKW-Produktion  

## Nächste Schritte

- [Biologische Komponenten](biological.md): Fermenter und Prozesssteuerung  
- [Energiekomponenten](energy.md): BHKW und Wärmesysteme  
- [Fütterungskomponenten](feeding.md): Lagerung und Dosierung  
- [API-Referenz](../../api/mechanical.md): Detaillierte Klassendokumentation  
