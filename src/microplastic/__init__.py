"""microplastic — Microplastic fate, transport, and fragmentation modeling in freshwater watersheds."""

from microplastic.core import (
    EcologicalRiskAssessor,
    FragmentationKinetics,
    MicroplasticParticle,
    ParticleShape,
    PlasticProperties,
    PolymerType,
    SourceApportionment,
    TransportModel,
    WatershedReach,
)

__all__ = [
    "PolymerType",
    "ParticleShape",
    "PlasticProperties",
    "MicroplasticParticle",
    "WatershedReach",
    "TransportModel",
    "FragmentationKinetics",
    "SourceApportionment",
    "EcologicalRiskAssessor",
]

__version__ = "0.1.0"
