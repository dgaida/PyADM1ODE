import inspect
import os

from pyadm1.components.biological.digester import Digester
from pyadm1.components.biological.separator import Separator
from pyadm1.components.energy.biogas_upgrading import BiogasUpgrading
from pyadm1.components.energy.boiler import Boiler
from pyadm1.components.energy.chp import CHP
from pyadm1.components.energy.flare import Flare
from pyadm1.components.energy.gas_storage import GasStorage
from pyadm1.components.energy.heating import HeatingSystem
from pyadm1.components.feeding.feeder import Feeder
from pyadm1.components.feeding.substrate_storage import SubstrateStorage
from pyadm1.components.mechanical.mixer import Mixer
from pyadm1.components.mechanical.pump import Pump
from pyadm1.components.sensors.chemical import ChemicalSensor
from pyadm1.components.sensors.gas import GasSensor
from pyadm1.components.sensors.physical import PhysicalSensor
from pyadm1.configurator.connection_manager import Connection, ConnectionManager
from pyadm1.configurator.plant_builder import BiogasPlant
from pyadm1.configurator.plant_configurator import PlantConfigurator
from pyadm1.simulation.parallel import MonteCarloConfig, ParallelSimulator, ParameterSweepConfig, ScenarioResult
from pyadm1.simulation.simulator import Simulator
from pyadm1.substrates.feedstock import Feedstock, SubstrateParams, SubstrateRegistry


def get_full_doc(obj):
    doc = inspect.getdoc(obj)
    if not doc:
        return "No documentation available."
    return doc


def generate_skill_md(output_path):
    classes_to_document = [
        # Substrate and influent toolbox
        SubstrateParams,
        SubstrateRegistry,
        Feedstock,
        # Plant assembly toolbox
        Connection,
        ConnectionManager,
        BiogasPlant,
        PlantConfigurator,
        # Biological components
        Digester,
        Separator,
        # Energy components
        CHP,
        GasStorage,
        Flare,
        HeatingSystem,
        Boiler,
        BiogasUpgrading,
        # Mechanical and feeding components
        Pump,
        Mixer,
        SubstrateStorage,
        Feeder,
        # Sensor components
        PhysicalSensor,
        ChemicalSensor,
        GasSensor,
        # Simulation helpers
        Simulator,
        ParallelSimulator,
        ScenarioResult,
        ParameterSweepConfig,
        MonteCarloConfig,
    ]

    content = "# PyADM1ODE Simulation Model Creation Skill\n\n"
    content += "This document provides the full API documentation for the public classes and methods used to create, connect, simulate, and analyze PyADM1ODE biogas plant models.\n\n"

    for cls in classes_to_document:
        content += f"## {cls.__name__}\n\n"
        content += f"```python\n{cls.__name__}\n```\n\n"
        content += f"{get_full_doc(cls)}\n\n"

        methods = [
            m for m in inspect.getmembers(cls, predicate=inspect.isroutine) if not m[0].startswith("_") or m[0] == "__init__"
        ]

        if methods:
            content += f"### Methods for {cls.__name__}\n\n"
            for name, func in methods:
                try:
                    sig = str(inspect.signature(func))
                except (ValueError, TypeError):
                    sig = "(...)"
                content += f"#### {name}\n\n"
                content += f"```python\n{name}{sig}\n```\n\n"
                content += f"{get_full_doc(func)}\n\n"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Generated Skill.md at: {output_path}")


if __name__ == "__main__":
    generate_skill_md("docs/en/user_guide/Skill.md")
    generate_skill_md("docs/de/user_guide/Skill.md")
