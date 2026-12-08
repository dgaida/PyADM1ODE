# Energiekomponenten

Komponenten für Energieerzeugung, -umwandlung und -speicherung in Biogasanlagen.

## CHP (Combined Heat and Power)

Blockheizkraftwerk zur Umwandlung von Biogas in Strom und Wärme.

### Parameter

```python
configurator.add_chp(
    chp_id="chp_main",
    P_el_nom=500.0,        # Elektrische Nennleistung [kW]
    eta_el=0.40,           # Elektrischer Wirkungsgrad (40%)
    eta_th=0.45,           # Thermischer Wirkungsgrad (45%)
    name="Haupt-BHKW",
    P_th_nom=None,         # Thermische Nennleistung [kW]; None = kein Deckel
)
```

Ohne `P_th_nom` folgt die Wärme dem Strom über `eta_th / eta_el`. Mit dem
Parameter ist `P_th` auf diese Nennleistung begrenzt, wie es die
Wärmetauscher eines realen Aggregats sind; der Strom bleibt unberührt.

### Typische BHKW-Spezifikationen

| Typ | Größe [kW_el] | η_el | η_th | Gasbedarf [m³/d @ 60% CH4] |
|------|--------------|------|------|---------------------------|
| Klein | 100-250 | 0.38 | 0.48 | 600-1500 |
| Mittel | 250-750 | 0.40 | 0.45 | 1500-4500 |
| Groß | 750-2000 | 0.42 | 0.43 | 4500-12000 |

### Technologieoptionen

```python
# Gasmotor (am häufigsten)
chp_engine = configurator.add_chp(
    "chp1", P_el_nom=500, eta_el=0.40, eta_th=0.45
)

# Mikroturbine (100-500 kW)
chp_turbine = configurator.add_chp(
    "chp2", P_el_nom=250, eta_el=0.30, eta_th=0.55
)

# Hocheffizient (>1 MW)
chp_large = configurator.add_chp(
    "chp3", P_el_nom=1500, eta_el=0.42, eta_th=0.43
)
```

### Ausgaben

```python
{
    'P_el': 450.0,              # Elektrische Leistung [kW]
    'P_th': 506.3,              # Thermische Leistung [kW]
    'Q_gas_consumed': 2700.0,   # Gasverbrauch [m³/d]
}
```

### Erweiterte BHKW-Steuerung

```python
# Variable Laststeuerung
inputs = {
    'Q_ch4': 800.0,           # Verfügbares Methan [m³/d]
    'load_setpoint': 0.75     # Betrieb bei 75% Kapazität
}
result = chp.step(t, dt, inputs)
```

### Leistungsberechnung

BHKW berechnen Leistung basierend auf verfügbarem Methan:

```python
# Methan-Energieinhalt: ~10 kWh/m³
E_ch4 = 10.0  # kWh/m³

# Verfügbare Leistung aus Methan
P_available = Q_ch4_available / 24.0 * E_ch4  # kW

# Elektrische Leistung
P_el = min(P_el_nom, P_available * eta_el)

# Thermische Leistung
P_th = P_el * eta_th / eta_el

# Gasverbrauch
Q_ch4_consumed = P_el / eta_el * 24.0 / E_ch4  # m³/d
Q_gas_consumed = Q_ch4_consumed / CH4_fraction # m³/d Biogas
```

#### Methangehalt des Gases

Das BHKW verbrennt das Gas mit seinem tatsächlichen Methangehalt; mageres Gas
bedeutet mehr Biogas für dieselbe Leistung. Der Gehalt wird in dieser
Reihenfolge bestimmt:

1. `Q_ch4_supplied_m3_per_day` / `Q_gas_supplied_m3_per_day` aus dem Gasspeicher,  
2. ein Eingang `CH4_fraction`,  
3. `Q_ch4` / `Q_gas` eines direkt verbundenen Fermenters,  
4. `ch4_content_default` (Konstruktorargument, Standard 0,60), wenn die Quelle  
   gar keine Zusammensetzung liefert.

`BiogasPlant.step` bemisst den Gasbedarf an jedem Speicher nach dem
Methananteil, den dieser Speicher aktuell enthält. Der verwendete Anteil steht
als `CH4_fraction` in den BHKW-Ausgaben.

Der Heizwert von Methan ist das Konstruktorargument `lhv_ch4`
(Standard 10,0 kWh/m³) von `CHP` und `Boiler`.

Kessel und Fackel verbrennen dasselbe Gas:

- `Boiler` verwendet `lhv_ch4 * CH4_fraction` als Biogas-Heizwert, wenn seine  
  Gasversorgung einen `CH4_fraction` meldet; der pauschale `lhv_biogas`
  (6,0 kWh/m³ bei 60 % CH4) gilt nur ohne Zusammensetzung. Der verwendete Wert
  steht als `lhv_biogas_actual` in den Ausgaben.  
- `Flare` übernimmt `CH4_fraction` aus dem Eingang, sonst ihren  
  `ch4_fraction_default` (0,6), und gibt das unverbrannte Methan als
  `CH4_slip_m3` neben `CH4_destroyed_m3` aus.

## Heizsystem

Hält Fermentertemperatur mittels BHKW-Abwärme und Zusatzheizung.

### Parameter

```python
configurator.add_heating(
    heating_id="heating_main",
    target_temperature=308.15,      # Zieltemperatur [K]
    heat_loss_coefficient=None,     # UA [kW/K]; None = vom Fermenter, sonst 0.5
    name="Hauptfermenter-Heizung",
    digester_id="main_digester",    # Fermenter, den dieses System beheizt (optional)
    efficiency=1.0,                 # Anteil der Quellenwärme, der im Fermenter ankommt
    internal_heat=True,             # Reaktionswärme und Rührwerksdissipation anrechnen
)
```

`digester_id` verbindet den Fermenter mit dem Heizsystem. Erst dann erhält die
Heizung die Fermentertemperatur, die Substratzufuhr (nötig für den
Prozesswärmeterm) und den `heat_loss_coefficient` des Fermenters. Ohne die
Verbindung wird nur der pauschale Wärmeverlustterm berechnet. Der
Wärmeverlustkoeffizient wird in dieser Reihenfolge bestimmt:

1. `heat_loss_coefficient`, der dem Heizsystem übergeben wurde,  
2. der Wert, den der verbundene Fermenter aus seinen k-Werten ableitet,  
3. 0,5 kW/K.  

### Wärmeverlustkoeffizienten

| Isolierung | k [kW/K] | Beschreibung |
|------------|----------|-------------|
| Ausgezeichnet | 0.3-0.4 | Modern, gut isoliert |
| Gut | 0.4-0.6 | Standard-Isolierung |
| Schlecht | 0.6-1.0 | Alt oder minimale Isolierung |

### Ausgaben

```python
{
    'Q_heat_demand': 22.5,       # Wärmebedarf des Fermenters [kW]
    'Q_heat_supplied': 22.5,     # Im Fermenter ankommende Wärme [kW]
    'P_th_used': 22.5,           # Dem BHKW entnommene Wärme [kW]
    'P_aux_heat': 0.0,           # Entnommene Zusatzheizung [kW]
    'Q_heat_loss': 14.4,         # Verlust über Wand, Dach und Boden [kW]
    'Q_heat_feed': 23.1,         # Wärme zum Aufheizen des Substrats [kW]
    'Q_heat_inflow': 0.0,        # Wärme zum Aufheizen von Flüssigkeit aus anderen Behältern [kW]
    'Q_heat_reaction': 13.7,     # Angerechnete Reaktionswärme [kW]
    'Q_heat_mixing': 1.4,        # Angerechnete Rührwerksdissipation [kW]
    'Q_heat_surplus': 0.0        # Innere Wärme über Verlust und Aufheizung hinaus [kW]
}
```

### Wärmebedarfsberechnung

```python
# Wärmebedarf = Wärmeverlust + Substraterwärmung + Flüssigkeit aus anderen Behältern
#               - im Behälter frei werdende Wärme
Q_loss = UA * (T_digester - T_ambient)                          # [kW]
Q_feed = Σ_i Q_i * ρ_i * c_p,i * (T_target - T_substrate,i)     # [kW]
Q_inflow = Q_liquid_in * ρ * c_p * (T_digester - T_liquid_in)   # [kW]
Q_internal = Q_reaction + Q_mixing                              # [kW]
Q_demand = max(0, Q_loss + Q_feed + Q_inflow - Q_internal)      # [kW]

# Die Quellen liefern mehr, wenn ein Teil der Wärme unterwegs verloren geht
Q_source = Q_demand / efficiency

# Nutze zuerst BHKW-Wärme, dann Zusatzheizung
P_th_used = min(P_th_available, Q_source)
P_aux = Q_source - P_th_used
```

`Q_inflow` erfasst den Ablauf eines vorgeschalteten Fermenters und das
Rezirkulat (`Q_liquid_in` des Fermenters). Die Flüssigkeit kommt mit der
Temperatur des Behälters an, aus dem sie stammt. Ein kälterer Behälter erhöht
den Bedarf; ein wärmerer, etwa eine thermophile Stufe vor einer mesophilen,
senkt ihn, und `Q_heat_inflow` ist dann negativ. Die Dichte beträgt
1000 kg/m³, die Wärmekapazität ist die von Wasser, wobei die Trockensubstanz
als Kohlenhydrat zählt (Choi und Okos, 1986): 3,9 bis 4,1 kJ/(kg·K) bei 5 bis
10 % Trockensubstanz. Beispiel: 10 m³/d aus einem Nachgärer mit 30 °C in
einen Fermenter mit 42 °C benötigen 5,5 kW.

### Innere Wärmequellen

Zwei Wärmeströme entstehen im Behälter selbst und senken den Bedarf:

- **Reaktionswärme** (`Q_reaction`): die Enthalpie, die bei der anaeroben Umsetzung frei wird. Der Fermenter meldet sie als `P_reaction_heat`.  
- **Rührwerksdissipation** (`Q_mixing`): die Wellenleistung der Rührwerke am Fermenter (`P_dissipated`). Sie endet als Wärme in der Flüssigkeit; die Motorverluste zählen nicht mit.  

Die Reaktionswärme folgt der Reaktions**enthalpie** ΔH jedes
Aufnahmeprozesses, entnommen aus Tabelle 3 von Lübken et al. (2007):

| Prozess | Reaktion | ΔH [kJ/mol] |
|---------|----------|-------------|
| Zuckeraufnahme | Glucose → 2 Acetat + 2 CO₂ + 4 H₂ | +89,5 |
| Aminosäureaufnahme | Alanin + 2 Glycin → 3 Acetat + CO₂ + 3 NH₄⁺ | −4,0 |
| LCFA-Aufnahme | Palmitat → 8 Acetat + 14 H₂ | +966,2 |
| Valerataufnahme | Valerat → Propionat + Acetat + 2 H₂ | +136,2 |
| Butyrataufnahme | Butyrat → 2 Acetat + 2 H₂ | +137,0 |
| Propionataufnahme | Propionat → Acetat + CO₂ + 3 H₂ | +204,7 |
| Acetataufnahme | Acetat + H⁺ → CH₄ + CO₂ | +16,2 |
| Wasserstoffaufnahme | 4 H₂ + CO₂ → CH₄ + 2 H₂O (je mol H₂) | −63,2 |

Die meisten Schritte nehmen Wärme auf; die Wasserstoffverwerter geben sie ab.
Über die vollständige Umsetzung summiert ergibt Glucose −130,9 kJ/mol, etwa
4,7 % ihres Brennwerts. Standardbildungsenthalpien aus dem NIST Chemistry
WebBook ergeben für dieselbe Umsetzung −133,2 kJ/mol. Das Modell macht aus
der Tabelle ein Enthalpieniveau je Stoff und wendet es mit seiner eigenen
Produktaufteilung an; die Summe für ein Substrat hängt deshalb nicht vom
Abbauweg ab (`pyadm1.core.reaction_heat`).

Der Wärmeterm der Veröffentlichung selbst verwendet eine andere Spalte dieser
Tabelle, eine um die ATP-Bildung korrigierte Gibbs-Energie (ΔE). Die
Wärmefreisetzung folgt der Enthalpie, deshalb wird hier die Spalte ΔH benutzt.

Grenzen des Terms:

- Der in Biomasse eingebaute Substratanteil setzt keine Wärme frei.  
- Desintegration, Hydrolyse und Zerfall gelten als wärmeneutral.  
- CO₂ zählt als Gas; gelöst bleibendes CO₂ setzt zusätzliche Wärme frei, die nicht enthalten ist.  

Für die Beispielanlage (1200 m³, 11,4 t/d Maissilage und 6,1 t/d Rindergülle,
42 °C, 10 °C außen) stehen 14,4 kW Verlust und 23,1 kW Substraterwärmung
13,7 kW Reaktionswärme und 1,4 kW Rührwerksdissipation gegenüber: Der Bedarf
sinkt von 37,5 auf 22,5 kW. Übersteigen die inneren Quellen Verlust und
Substraterwärmung, ist der Bedarf null, und der Überschuss wird als
`Q_heat_surplus` gemeldet. Die Fermentertemperatur ist im Modell ein fester
Betriebspunkt, der Behälter erwärmt sich also nicht; eine solche
Selbsterwärmung wird in der Praxis bei kohlenhydratreicher Fütterung
beobachtet (Lindorfer et al. 2006).

`internal_heat=False` liefert den Bedarf allein aus Wärmeverlust und
Substraterwärmung, wie bis Version 0.7.4.

Quellen:

- Lübken, M., Wichern, M., Schlattmann, M., Gronauer, A., Horn, H. (2007): Modelling the energy balance of an anaerobic digester fed with cattle manure and renewable energy crops. *Water Research* 41(18), 4085–4096. [doi:10.1016/j.watres.2007.05.061](https://doi.org/10.1016/j.watres.2007.05.061)  
- Liu, J.-S., Marison, I. W., von Stockar, U. (2001): Microbial growth by a net heat up-take: a calorimetric and thermodynamic study on acetotrophic methanogenesis by *Methanosarcina barkeri*. *Biotechnology and Bioengineering* 75(2), 170–180. [doi:10.1002/bit.1176](https://doi.org/10.1002/bit.1176)  
- Lindorfer, H., Braun, R., Kirchmayr, R. (2006): Self-heating of anaerobic digesters using energy crops. *Water Science & Technology* 53(8), 159–166. [doi:10.2166/wst.2006.246](https://doi.org/10.2166/wst.2006.246)  
- NIST Chemistry WebBook, SRD 69: enthalpies of formation of [methane](https://webbook.nist.gov/cgi/cbook.cgi?ID=C74828&Mask=1), [carbon dioxide](https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=1) and [α-D-glucose](https://webbook.nist.gov/cgi/cbook.cgi?ID=C492626&Mask=2).  

### Außentemperatur

`T_ambient` ist eine Einstellung auf Anlagenebene. `BiogasPlant` übergibt den
Wert in jedem Schritt an alle Heizsysteme. Er geht nur in den Wärmeverlustterm
ein.

```python
plant = BiogasPlant("My Plant", T_ambient=278.15)  # 5 °C; Standard 288.15 (15 °C)

plant.T_ambient = 268.15   # kann zwischen Schritten geändert werden, z. B. aus Wetterdaten
```

Ein `HeatingSystem`, das ohne Anlage einzeln gerechnet wird, fällt weiterhin auf
15 °C zurück, sofern `T_ambient` nicht in den Step-Eingängen übergeben wird.

### Bodentemperatur

Die Bodenplatte verliert Wärme an das Erdreich, nicht an die Außenluft.
`T_ground` ist die zweite Temperatur auf Anlagenebene, mit einem Standardwert
von 283,15 K (10 °C) — unter der Bodenplatte über das Jahr etwa konstant.

```python
plant = BiogasPlant("My Plant", T_ambient=268.15, T_ground=281.15)
```

Sie wirkt nur, wenn der Wärmeverlustkoeffizient aus den k-Werten des
Fermenters stammt, denn nur dann ist der Bodenanteil
(`digester.heat_loss_coefficient_ground`) bekannt:

```python
Q_loss = (UA - UA_ground) * (T_digester - T_ambient) + UA_ground * (T_digester - T_ground)
```

Ein pauschaler `heat_loss_coefficient` (dem Heizsystem übergeben oder der
Standardwert 0,5 kW/K) wirkt als Ganzes gegen `T_ambient`.

### Substrattemperatur

Der Prozesswärmeterm ist unabhängig von der Außentemperatur: Gülle aus dem
Stall oder Silage aus dem Fahrsilo folgt nicht der Außenluft. Jedes Substrat
wird von seiner eigenen Lagertemperatur aus aufgeheizt, dem Feld `Temp` (°C)
seiner Substratdefinition; Substrate ohne Angabe starten bei 15 °C. Mit
`T_substrate` [K] in den Step-Eingängen lässt sich die Eintrittstemperatur für
alle Substrate überschreiben.

### Beispiel: Mehrstufige Heizung

```python
from pyadm1.configurator import BiogasPlant, PlantConfigurator
from pyadm1.substrates import Feedstock

feedstock = Feedstock(feeding_freq=48)
plant = BiogasPlant("Zweistufige Anlage")
config = PlantConfigurator(plant, feedstock)

# Zwei Fermenter mit unterschiedlichen Temperaturen
config.add_digester("hydro", V_liq=500, T_ad=328.15)  # 55°C
config.add_digester("main", V_liq=2000, T_ad=308.15)  # 35°C

# Ein BHKW
config.add_chp("chp1", P_el_nom=500)

# Separate Heizungen für jeden Fermenter
config.add_heating("heat_hydro", target_temperature=328.15, heat_loss_coefficient=0.3)
config.add_heating("heat_main", target_temperature=308.15, heat_loss_coefficient=0.5)

# Verbinde BHKW mit beiden Heizungen
config.auto_connect_chp_to_heating("chp1", "heat_hydro")
config.auto_connect_chp_to_heating("chp1", "heat_main")

# Simulieren
plant.initialize()
results = plant.simulate(duration=30, dt=1/24, save_interval=1.0)

# Analysiere Wärmeverteilung
final = results[-1]
print(f"Hydrolyse-Heizung: {final['components']['heat_hydro']['Q_heat_supplied']:.1f} kW")
print(f"Haupt-Heizung: {final['components']['heat_main']['Q_heat_supplied']:.1f} kW")
print(f"Zusatzheizung Hydrolyse: {final['components']['heat_hydro']['P_aux_heat']:.1f} kW")
print(f"Zusatzheizung Haupt: {final['components']['heat_main']['P_aux_heat']:.1f} kW")
```

## Gasspeicher

Biogasspeicher mit Druckmanagement (wird automatisch pro Fermenter erstellt).

### Typen

```python
from pyadm1.components.energy import GasStorage

# Niederdruckmembranspeicher (am häufigsten)
storage_membrane = GasStorage(
    component_id="storage1",
    storage_type="membrane",
    capacity_m3=1000.0,      # Kapazität bei STP [m³]
    p_min_bar=0.95,          # Minimaldruck [bar]
    p_max_bar=1.05,          # Maximaldruck [bar]
    initial_fill_fraction=0.1
)

# Domespeicher
storage_dome = GasStorage(
    component_id="storage2",
    storage_type="dome",
    capacity_m3=500.0,
    p_min_bar=0.98,
    p_max_bar=1.02
)

# Hochdruck-Komprimiertspeicher
storage_compressed = GasStorage(
    component_id="storage3",
    storage_type="compressed",
    capacity_m3=100.0,
    p_min_bar=10.0,
    p_max_bar=200.0
)
```

### Ausgaben

```python
{
    'stored_volume_m3': 450.0,       # Aktueller Speicherstand [m³ STP]
    'pressure_bar': 1.01,            # Aktueller Druck [bar]
    'utilization': 0.45,             # Füllstand (0-1)
    'vented_volume_m3': 0.0,         # Abgefackeltes Gas dieses Schritts [m³]
    'Q_gas_supplied_m3_per_day': 2700.0, # Bereitgestelltes Gas [m³/d]
    'Q_ch4_supplied_m3_per_day': 1458.0, # Methan in dieser Menge [m³/d]
    'CH4_fraction': 0.54,            # CH4-Anteil des gespeicherten Gases (0-1)
    'CO2_fraction': 0.44             # CO2-Anteil des gespeicherten Gases (0-1)
}
```

### Gaszusammensetzung

Der Speicher führt den CH4- und CO2-Volumenanteil seines Inhalts; der Rest ist
H2, Wasserdampf und Spurengase. Das Gas gilt als ideal durchmischt: Der Zufluss
wird zuerst eingemischt, und alles, was im selben Schritt den Speicher verlässt
(Entnahme, Überlauf, Sicherheitsabblasung), hat die gemischte Zusammensetzung.

```python
storage = GasStorage("storage", capacity_m3=1000.0,
                     initial_ch4_fraction=0.60, initial_co2_fraction=0.40)

storage.step(t, dt, {
    "Q_gas_in_m3_per_day": 2500.0,
    "Q_ch4_in_m3_per_day": 1350.0,   # optional; ohne Angabe gilt der Zufluss
    "Q_co2_in_m3_per_day": 1100.0,   # als gleich zusammengesetzt wie der Inhalt
})
```

Innerhalb einer Anlage werden `Q_ch4` und `Q_co2` des Fermenters automatisch
durchgereicht, und sowohl das BHKW als auch die Biogasaufbereitung erhalten den
tatsächlichen Methangehalt statt einer festen Annahme.

### Druckmodell

Der Speicher schätzt den Druck basierend auf gespeichertem Volumen:

**Niederdruck (membrane/dome):**

```text
p = p_atm + frac * (p_max - p_atm)
```

**Hochdruck (compressed):**

```text
p = p_min + frac^α * (p_max - p_min)  # α > 1 für nichtlinearen Anstieg
```

### Sicherheitsventing

Zufluss und Bedarf eines Schritts wirken gemeinsam auf den Speicher. Abgeblasen
wird nur, was nach der Versorgung der Verbraucher über der Kapazität liegt:

```python
stored = stored + inflow - supplied
vented = max(0.0, stored - capacity)
```

Die abgeblasene Menge hängt deshalb nicht von der Schrittweite ab: Ein Speicher
mit 300 m³, der 2400 m³/d erhält und 2000 m³/d abgibt, bläst mit Stunden- und
mit Tagesschritten dieselbe Menge ab.

### Gasbilanz in einer Anlage

`BiogasPlant.step()` rechnet jeden Gasspeicher einmal je Anlagenschritt:

- **Produktion** aller Fermenter, die über eine Gasverbindung angeschlossen sind, fließt zu.  
- **Bedarf** aller BHKW und Aufbereitungen am Speicher wird addiert. Reicht der Speicher nicht, erhält jeder Verbraucher einen Anteil im Verhältnis zu seinem Bedarf.  
- **Abgeblasenes Gas** geht an die Fackel des Speichers. Eine direkt am Speicher angeschlossene Fackel hat Vorrang; sonst wird die Fackel hinter dem ersten Verbraucher genutzt (`add_chp()` und `add_bgaa()` legen diese an). Ohne Fackel entweicht das Gas unverbrannt.  
- Ein **Heizkessel** an einem Speicher verbrennt Gas, das nach den Hauptverbrauchern übrig ist. Er deckt die Zusatzwärme (`P_aux_heat`) der angeschlossenen Heizungen und meldet den nicht gedeckten Rest als `P_th_unmet`.  

Über jeden Zeitraum gilt: erzeugt = verbrannt + abgeblasen + Änderung des Speicherinhalts.

## Fackel

Sicherheitssystem zur Verbrennung von überschüssigem Biogas.

```python
from pyadm1.components.energy import Flare

flare = Flare(
    component_id="flare1",
    destruction_efficiency=0.98,  # 98% CH4 zerstört
    name="Notfackel"
)
```

### Ausgaben

```python
{
    'vented_volume_m3': 0.0,         # Verbranntes Volumen dieses Schritts [m³]
    'cumulative_vented_m3': 125.5,   # Kumulativ verbranntes Volumen [m³]
    'CH4_destroyed_m3': 0.0,         # Zerstörtes CH4 dieses Schritts [m³]
    'CH4_slip_m3': 0.0               # Unverbrannt durchgehendes CH4 dieses Schritts [m³]
}
```

### Fackelsteuerung

In einer Anlage erhält die Fackel das Gas, das ihr Speicher abbläst, und das
Gas, das eine Aufbereitung nicht aufnehmen kann. Sie brennt, wenn:  
- der Gasspeicher voll ist und die Produktion den Bedarf übersteigt  
- das BHKW weniger Gas verbraucht, als produziert wird  

Einzeln betrieben wird die Fackel über ihre Eingänge angesteuert:

```python
# Gas vom Speicher zur Fackel
flare_inputs = {
    'Q_gas_in_m3_per_day': vented_gas,
    'CH4_fraction': 0.6  # 60% Methan im Biogas
}

result = flare.step(t, dt, flare_inputs)
print(f"Zerstörtes CH4: {result['CH4_destroyed_m3']:.2f} m³")
```

## Strombilanz

Eigenstrom ist der Strom, den die Anlage selbst verbraucht. Jeder Verbraucher
meldet ihn als `P_consumed` [kW]:

| Komponente        | Quelle von `P_consumed`                                             |
|-------------------|---------------------------------------------------------------------|
| `Mixer`, `Pump`   | Hydraulik- bzw. Rührleistungsmodell                                 |
| `Feeder`          | `specific_energy` [kWh/t FM], sonst Kurve aus `power_installed`     |
| `Separator`       | `specific_energy` [kWh/t FM]                                        |
| `BiogasUpgrading` | `specific_electricity` [kWh/m³ Rohgas], Standard 0,25               |
| `CHP`             | `own_consumption_fraction` der Bruttoleistung `P_el`, Standard 0,03 |

Das BHKW behält `P_el` als Bruttoleistung und ergänzt `P_el_net`. Die Anlage
summiert alles:

```python
plant.step(dt)
balance = plant.get_electricity_balance()
# {'P_el_produced': 500.0, 'P_el_consumed': 41.3, 'P_el_net': 458.7,
#  'own_consumption_fraction': 0.083, 'consumers': {'chp': 15.0, 'mixer_main': 11.2, ...},
#  'energy_produced_kwh': ..., 'energy_consumed_kwh': ..., 'energy_net_kwh': ...}
```

Die kumulierten Energien laufen mit jedem `step()` mit und werden mit der
Anlage gespeichert. Die Standardwerte für die BHKW-Nebenaggregate und die
Aufbereitung sind typische Werte; setze sie aus dem Datenblatt des
tatsächlichen Aggregats.

## Vollständiges Energiesystem

### Integrierte Energiekette

```python
from pyadm1.configurator import BiogasPlant, PlantConfigurator
from pyadm1.substrates import Feedstock

# Setup
feedstock = Feedstock(feeding_freq=48)
plant = BiogasPlant("Energieoptimierte Anlage")
config = PlantConfigurator(plant, feedstock)

# Fermenter
digester, _ = config.add_digester(
    "main_digester",
    V_liq=2000,
    V_gas=300,
    Q_substrates=[15, 10, 0, 0, 0, 0, 0, 0, 0, 0]
)

# BHKW
config.add_chp("chp1", P_el_nom=500, eta_el=0.40, eta_th=0.45)

# Heizung
config.add_heating("heat1", target_temperature=308.15, heat_loss_coefficient=0.5)

# Auto-Verbindungen (erstellt auch automatisch Fackel)
config.auto_connect_digester_to_chp("main_digester", "chp1")
config.auto_connect_chp_to_heating("chp1", "heat1")

# Simulieren
plant.initialize()
results = plant.simulate(duration=30, dt=1/24, save_interval=1.0)

# Energiebilanz
def energy_balance(results):
    """Berechne Energiebilanz der Anlage"""
    final = results[-1]
    comp = final['components']

    # Gasproduktion
    Q_gas = comp['main_digester']['Q_gas']  # m³/d
    Q_ch4 = comp['main_digester']['Q_ch4']  # m³/d
    E_gas = Q_ch4 * 10.0  # kWh/d (10 kWh/m³ CH4)

    # BHKW-Ausgabe
    P_el = comp['chp1']['P_el']  # kW
    P_th = comp['chp1']['P_th']  # kW
    E_el = P_el * 24  # kWh/d
    E_th = P_th * 24  # kWh/d

    # Wärmebedarf
    Q_heat = comp['heat1']['Q_heat_supplied']  # kW
    E_heat_needed = Q_heat * 24  # kWh/d

    # Wirkungsgrade
    eta_el_actual = E_el / E_gas if E_gas > 0 else 0
    eta_th_actual = E_th / E_gas if E_gas > 0 else 0
    eta_total = (E_el + E_th) / E_gas if E_gas > 0 else 0

    # Wärmenutzung
    heat_utilization = E_heat_needed / E_th if E_th > 0 else 0

    return {
        'E_gas': E_gas,
        'E_el': E_el,
        'E_th': E_th,
        'E_heat_needed': E_heat_needed,
        'eta_el': eta_el_actual,
        'eta_th': eta_th_actual,
        'eta_total': eta_total,
        'heat_utilization': heat_utilization,
        'excess_heat': max(0, E_th - E_heat_needed)
    }

balance = energy_balance(results)
print("\nEnergiebilanz:")
print(f"Gasenergie: {balance['E_gas']:.0f} kWh/d")
print(f"Strom: {balance['E_el']:.0f} kWh/d (η={balance['eta_el']:.1%})")
print(f"Wärme: {balance['E_th']:.0f} kWh/d (η={balance['eta_th']:.1%})")
print(f"Gesamtwirkungsgrad: {balance['eta_total']:.1%}")
print(f"Wärmenutzung: {balance['heat_utilization']:.1%}")
print(f"Überschusswärme: {balance['excess_heat']:.0f} kWh/d")
```

## Optimierungsstrategien

### 1. Wärmenutzungsoptimierung

```python
def optimize_heat_utilization(plant, results):
    """Optimiere Wärmenutzung durch Lastmanagement"""

    # Analysiere Wärmeüberschuss
    excess_heat = []
    for result in results:
        P_th = result['components']['chp1']['P_th']
        Q_heat = result['components']['heat1']['Q_heat_supplied']
        excess_heat.append(max(0, P_th - Q_heat))

    avg_excess = sum(excess_heat) / len(excess_heat)

    if avg_excess > 50:  # kW
        print(f"Durchschnittlicher Wärmeüberschuss: {avg_excess:.1f} kW")
        print("Optimierungsoptionen:")
        print("- Reduziere BHKW-Größe")
        print("- Füge zusätzliche Wärmenutzung hinzu (Trocknung, etc.)")
        print("- Nutze Wärmespeicher")

    return avg_excess

optimize_heat_utilization(plant, results)
```

### 2. Lastfolgebetrieb

```python
# BHKW-Laststeuerung basierend auf Gasproduktion
def load_following_control(Q_gas_available, P_el_nom):
    """Passe BHKW-Last an verfügbares Gas an"""

    # Minimale Last: 40% für stabile Verbrennung
    min_load = 0.4

    # Berechne optimale Last
    E_gas = Q_gas_available / 24 * 10  # kW
    load = min(1.0, max(min_load, E_gas / (P_el_nom / 0.40)))

    return load

# In Simulation anwenden
load_setpoint = load_following_control(Q_gas_available, 500)
chp_inputs = {
    'Q_gas_supplied_m3_per_day': Q_gas_available,
    'load_setpoint': load_setpoint
}
```

### 3. Gasspeicher-Management

```python
def manage_gas_storage(storage_state, chp_demand):
    """Optimiere Gasspeicher-Füllstand"""

    utilization = storage_state['utilization']
    pressure = storage_state['pressure_bar']

    # Ziel: 30-70% Füllstand für Flexibilität
    if utilization < 0.3:
        print("Niedriger Speicherstand - erhöhe Gasproduktion oder reduziere BHKW-Last")
        adjust_load = 0.8
    elif utilization > 0.7:
        print("Hoher Speicherstand - erhöhe BHKW-Last oder bereite Venting vor")
        adjust_load = 1.2
    else:
        adjust_load = 1.0

    return adjust_load

# In Simulation anwenden
load_adjustment = manage_gas_storage(storage.outputs_data, chp_demand)
```

## Leistungsmetriken

### BHKW-Verfügbarkeit

```python
def calculate_chp_availability(results, P_el_nom):
    """Berechne BHKW-Verfügbarkeit und Nutzung"""

    total_hours = len(results) / 24  # Tage * 24 h
    running_hours = sum(1 for r in results if r['components']['chp1']['P_el'] > 0) / 24

    availability = running_hours / total_hours

    # Lastfaktor: elektrische Leistung bezogen auf die Nennleistung
    load_factors = [r['components']['chp1']['P_el'] / P_el_nom for r in results]
    avg_load = sum(load_factors) / len(load_factors)

    return {
        'availability': availability,
        'running_hours': running_hours,
        'avg_load': avg_load,
        'full_load_hours': running_hours * avg_load
    }

metrics = calculate_chp_availability(results, P_el_nom=500)
print(f"BHKW-Verfügbarkeit: {metrics['availability']:.1%}")
print(f"Betriebsstunden: {metrics['running_hours']:.0f} h")
print(f"Durchschn. Last: {metrics['avg_load']:.1%}")
print(f"Volllaststunden: {metrics['full_load_hours']:.0f} h")
```

## Fehlerbehebung

### Problem: BHKW läuft nicht

**Diagnose:**

```python
chp_outputs = chp.step(t, dt, inputs)

if chp_outputs['P_el'] == 0:
    print("BHKW läuft nicht - prüfe:")
    print(f"- Verfügbares Gas: {inputs.get('Q_gas_supplied_m3_per_day', 0):.1f} m³/d")
    print(f"- Mindestgasbedarf: {P_el_nom / eta_el * 24 / 10:.1f} m³/d")
    print(f"- Speicherdruck: {storage.outputs_data['pressure_bar']:.2f} bar")
```

### Problem: Übermäßiges Venting

**Ursache:** Gasproduktion > BHKW-Verbrauch

**Lösung:**

```python
# Option 1: Erhöhe BHKW-Kapazität
config.add_chp("chp1", P_el_nom=750)  # Von 500 auf 750 kW

# Option 2: Füge zweites BHKW hinzu
config.add_chp("chp2", P_el_nom=250)

# Option 3: Vergrößere Gasspeicher
storage = GasStorage("storage1", capacity_m3=1500)  # Von 1000 auf 1500
```

### Problem: Unzureichende Wärme

**Diagnose:**

```python
heat_outputs = heating.step(t, dt, inputs)

if heat_outputs['P_aux_heat'] > 50:  # kW Zusatzheizung
    print("Hoher Zusatzheizungsbedarf:")
    print(f"- BHKW-Wärme: {heat_outputs['P_th_used']:.1f} kW")
    print(f"- Zusatzheizung: {heat_outputs['P_aux_heat']:.1f} kW")
    print("Lösungen:")
    print("- Verbessere Isolierung (reduziere k)")
    print("- Vergrößere BHKW")
    print("- Reduziere Fermentertemperatur")
```

## Nächste Schritte

- [Biologische Komponenten](biological.md): Fermenter und Prozesssteuerung  
- [Mechanische Komponenten](mechanical.md): Pumpen und Rührwerke  
- [Fütterungskomponenten](feeding.md): Lagerung und Dosierung  
- [API-Referenz](../../api/energy.md): Detaillierte Klassendokumentation  
