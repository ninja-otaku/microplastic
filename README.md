# microplastic

Microplastic fate, transport, and fragmentation modeling in freshwater watersheds.

## Overview

`microplastic` is a Python library for modeling how plastic particles move through river and stream networks. It covers:

- **Particle physics** — size classification, buoyancy, Stokes settling velocity
- **Watershed transport** — reach-based transport fractions, downstream load routing
- **Fragmentation kinetics** — photodegradation and mechanical breakup, daughter particle generation
- **Source apportionment** — emission factors for laundry, tire wear, personal care, packaging, agricultural mulch, and single-use plastics
- **Ecological risk** — predicted environmental concentration (PEC), risk quotients, and risk classification

## Installation

```bash
pip install microplastic
```

For visualization extras (matplotlib, folium):

```bash
pip install "microplastic[full]"
```

For development:

```bash
pip install -e ".[dev]"
```

## Quick Example

```python
from microplastic import (
    MicroplasticParticle,
    PolymerType,
    ParticleShape,
    WatershedReach,
    TransportModel,
    FragmentationKinetics,
    SourceApportionment,
    EcologicalRiskAssessor,
)

# Define a PET particle (denser than water, will settle)
particle = MicroplasticParticle(
    particle_id="pet_001",
    polymer=PolymerType.PET,
    shape=ParticleShape.FRAGMENT,
    size_um=500.0,
    mass_ng=10.0,
)

print(f"Size class: {particle.size_class}")          # LARGE_MICROPLASTIC
print(f"Buoyant: {particle.is_buoyant}")             # False
print(f"Settling velocity: {particle.settling_velocity_m_s:.4e} m/s")

# Define watershed reaches
reach1 = WatershedReach("r1", "Upper Reach", length_km=5.0, width_m=8.0, depth_m=1.5, flow_velocity_m_s=0.3)
reach2 = WatershedReach("r2", "Lower Reach", length_km=10.0, width_m=15.0, depth_m=2.5, flow_velocity_m_s=0.5)

print(f"Reach 1 volume: {reach1.volume_m3:.0f} m³")
print(f"Reach 1 travel time: {reach1.travel_time_hours:.2f} hours")

# Model downstream transport
model = TransportModel()
downstream_load = model.downstream_load(input_g=100.0, particle=particle, reaches=[reach1, reach2])
print(f"Downstream load: {downstream_load:.2f} g (from 100 g input)")

# Fragmentation
fk = FragmentationKinetics()
aged_size = fk.fragment_size(initial_size_um=500.0, days=90)
print(f"Size after 90 days: {aged_size:.1f} µm")

daughters = fk.generate_daughters(particle, days=30)
print(f"Generated {len(daughters)} daughter particles")

# Source apportionment for a city of 500,000
sa = SourceApportionment()
total_load = sa.total_load_kg(population=500_000)
dominant = sa.dominant_source(population=500_000)
print(f"Annual load: {total_load:.1f} kg/yr, dominant source: {dominant}")

# Ecological risk
era = EcologicalRiskAssessor()
pec = era.predicted_environmental_concentration(load_kg_yr=total_load, flow_m3_s=5.0)
rq = era.risk_quotient(pec)
risk = era.classify_risk(rq)
print(f"PEC: {pec:.4f} mg/L, RQ: {rq:.2f}, Risk: {risk}")
```

## Modules

| Module | Contents |
|--------|----------|
| `microplastic.core` | All models and data classes |

## License

Apache-2.0
