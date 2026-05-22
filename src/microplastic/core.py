from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import math
import numpy as np


class PolymerType(Enum):
    POLYETHYLENE = "POLYETHYLENE"
    POLYPROPYLENE = "POLYPROPYLENE"
    POLYSTYRENE = "POLYSTYRENE"
    PET = "PET"
    PVC = "PVC"
    NYLON = "NYLON"
    ACRYLIC = "ACRYLIC"
    POLYCARBONATE = "POLYCARBONATE"


class ParticleShape(Enum):
    FIBER = "FIBER"
    FRAGMENT = "FRAGMENT"
    PELLET = "PELLET"
    FILM = "FILM"
    SPHERE = "SPHERE"
    FOAM = "FOAM"


class PlasticProperties:
    DENSITY: dict[str, float] = {
        "PE": 0.95,
        "PP": 0.91,
        "PS": 1.05,
        "PET": 1.38,
        "PVC": 1.40,
        "NYLON": 1.14,
        "ACRYLIC": 1.18,
        "PC": 1.20,
    }

    _POLYMER_TO_KEY: dict[PolymerType, str] = {
        PolymerType.POLYETHYLENE: "PE",
        PolymerType.POLYPROPYLENE: "PP",
        PolymerType.POLYSTYRENE: "PS",
        PolymerType.PET: "PET",
        PolymerType.PVC: "PVC",
        PolymerType.NYLON: "NYLON",
        PolymerType.ACRYLIC: "ACRYLIC",
        PolymerType.POLYCARBONATE: "PC",
    }

    @classmethod
    def get_density(cls, polymer: PolymerType) -> float:
        key = cls._POLYMER_TO_KEY[polymer]
        return cls.DENSITY[key]

    @classmethod
    def is_buoyant(cls, polymer: PolymerType, water_density: float = 1.0) -> bool:
        return cls.get_density(polymer) < water_density


@dataclass
class MicroplasticParticle:
    particle_id: str
    polymer: PolymerType
    shape: ParticleShape
    size_um: float
    mass_ng: float
    age_days: int = 0

    @property
    def size_class(self) -> str:
        if self.size_um < 1:
            return "NANOPLASTIC"
        elif self.size_um < 100:
            return "SMALL_MICROPLASTIC"
        elif self.size_um < 1000:
            return "LARGE_MICROPLASTIC"
        else:
            return "MESOPLASTIC"

    @property
    def is_buoyant(self) -> bool:
        return PlasticProperties.is_buoyant(self.polymer)

    @property
    def settling_velocity_m_s(self) -> float:
        density_plastic_kg_m3 = PlasticProperties.get_density(self.polymer) * 1000.0
        density_water_kg_m3 = 1000.0
        # density_diff: water - plastic; negative for dense particles (settling), positive for buoyant
        density_diff = density_water_kg_m3 - density_plastic_kg_m3
        d = self.size_um * 1e-6  # m
        mu = 1e-3  # Pa·s (dynamic viscosity of water)
        v = (density_diff * 9.81 * d ** 2) / (18 * mu)
        return v  # negative means settling (denser than water), positive means rising


@dataclass
class WatershedReach:
    reach_id: str
    name: str
    length_km: float
    width_m: float
    depth_m: float
    flow_velocity_m_s: float
    upstream_reach_ids: list[str] = field(default_factory=list)

    @property
    def volume_m3(self) -> float:
        return self.length_km * 1000 * self.width_m * self.depth_m

    @property
    def travel_time_hours(self) -> float:
        return (self.length_km * 1000) / max(self.flow_velocity_m_s, 0.001) / 3600


class TransportModel:
    def transport_fraction(self, particle: MicroplasticParticle, reach: WatershedReach) -> float:
        v = particle.settling_velocity_m_s
        if v < 0:
            # settling particle
            settling_rate = (
                abs(v) * reach.travel_time_hours * 3600 / 1000 / reach.depth_m * reach.length_km
            )
            fraction_settled = min(1.0, settling_rate)
            return max(0.0, 1.0 - fraction_settled)
        else:
            # buoyant particle
            return 0.95

    def downstream_load(
        self, input_g: float, particle: MicroplasticParticle, reaches: list[WatershedReach]
    ) -> float:
        load = input_g
        for reach in reaches:
            load *= self.transport_fraction(particle, reach)
        return load


@dataclass
class FragmentationKinetics:
    k_photo: float = 0.01
    k_mech: float = 0.005

    def fragment_size(
        self, initial_size_um: float, days: float, uv_exposure_fraction: float = 0.5
    ) -> float:
        k_total = self.k_photo * uv_exposure_fraction + self.k_mech
        new_size = initial_size_um * math.exp(-k_total * days)
        return max(new_size, 0.1)

    def generate_daughters(
        self, particle: MicroplasticParticle, days: int = 30
    ) -> list[MicroplasticParticle]:
        daughter_size = self.fragment_size(particle.size_um / 2, days)
        daughters = []
        for i in range(4):
            daughters.append(
                MicroplasticParticle(
                    particle_id=f"{particle.particle_id}_d{i}",
                    polymer=particle.polymer,
                    shape=particle.shape,
                    size_um=daughter_size,
                    mass_ng=particle.mass_ng / 4.0,
                    age_days=particle.age_days + days,
                )
            )
        return daughters


class SourceApportionment:
    SOURCE_FACTORS: dict[str, float] = {
        "laundry": 0.25,
        "tire_wear": 0.12,
        "personal_care": 0.05,
        "packaging": 0.08,
        "agricultural_mulch": 0.30,
        "single_use_plastic": 0.10,
    }

    def annual_load_kg(self, source: str, population: int) -> float:
        factor = self.SOURCE_FACTORS[source]
        return factor * population * 365 / 1e6

    def dominant_source(self, population: int) -> str:
        return max(self.SOURCE_FACTORS, key=lambda s: self.annual_load_kg(s, population))

    def total_load_kg(self, population: int, sources: list[str] | None = None) -> float:
        if sources is None:
            sources = list(self.SOURCE_FACTORS.keys())
        return sum(self.annual_load_kg(s, population) for s in sources)


class EcologicalRiskAssessor:
    def predicted_environmental_concentration(
        self,
        load_kg_yr: float,
        flow_m3_s: float,
        removal_pct: float = 80.0,
    ) -> float:
        mass_g_per_s = load_kg_yr * 1000 / (365 * 24 * 3600) * (1 - removal_pct / 100)
        pec = mass_g_per_s / max(flow_m3_s, 1e-6) * 1000
        return pec  # mg/L

    def risk_quotient(self, pec: float, pnec: float = 0.1) -> float:
        return pec / pnec

    def classify_risk(self, rq: float) -> str:
        if rq < 0.1:
            return "NEGLIGIBLE"
        elif rq < 1.0:
            return "LOW"
        elif rq < 10.0:
            return "MODERATE"
        else:
            return "HIGH"
