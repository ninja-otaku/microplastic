"""Phase 1 tests for the microplastic package — 55+ assertions."""

from __future__ import annotations

import math
import pytest

from microplastic import (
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_particle(
    pid="p1",
    polymer=PolymerType.POLYETHYLENE,
    shape=ParticleShape.FRAGMENT,
    size_um=500.0,
    mass_ng=1.0,
    age_days=0,
) -> MicroplasticParticle:
    return MicroplasticParticle(
        particle_id=pid,
        polymer=polymer,
        shape=shape,
        size_um=size_um,
        mass_ng=mass_ng,
        age_days=age_days,
    )


def make_reach(
    rid="r1",
    name="Test Reach",
    length_km=1.0,
    width_m=10.0,
    depth_m=2.0,
    velocity=0.5,
) -> WatershedReach:
    return WatershedReach(
        reach_id=rid,
        name=name,
        length_km=length_km,
        width_m=width_m,
        depth_m=depth_m,
        flow_velocity_m_s=velocity,
    )


# ---------------------------------------------------------------------------
# MicroplasticParticle — size_class
# ---------------------------------------------------------------------------

class TestSizeClass:
    def test_nanoplastic(self):
        p = make_particle(size_um=0.5)
        assert p.size_class == "NANOPLASTIC"

    def test_nanoplastic_boundary(self):
        p = make_particle(size_um=0.99)
        assert p.size_class == "NANOPLASTIC"

    def test_small_microplastic_lower(self):
        p = make_particle(size_um=1.0)
        assert p.size_class == "SMALL_MICROPLASTIC"

    def test_small_microplastic_upper(self):
        p = make_particle(size_um=99.0)
        assert p.size_class == "SMALL_MICROPLASTIC"

    def test_large_microplastic_lower(self):
        p = make_particle(size_um=100.0)
        assert p.size_class == "LARGE_MICROPLASTIC"

    def test_large_microplastic_upper(self):
        p = make_particle(size_um=999.0)
        assert p.size_class == "LARGE_MICROPLASTIC"

    def test_mesoplastic(self):
        p = make_particle(size_um=1000.0)
        assert p.size_class == "MESOPLASTIC"

    def test_mesoplastic_large(self):
        p = make_particle(size_um=5000.0)
        assert p.size_class == "MESOPLASTIC"


# ---------------------------------------------------------------------------
# MicroplasticParticle — is_buoyant
# ---------------------------------------------------------------------------

class TestBuoyancy:
    def test_pe_buoyant(self):
        p = make_particle(polymer=PolymerType.POLYETHYLENE)
        assert p.is_buoyant is True

    def test_pp_buoyant(self):
        p = make_particle(polymer=PolymerType.POLYPROPYLENE)
        assert p.is_buoyant is True

    def test_pet_not_buoyant(self):
        p = make_particle(polymer=PolymerType.PET)
        assert p.is_buoyant is False

    def test_pvc_not_buoyant(self):
        p = make_particle(polymer=PolymerType.PVC)
        assert p.is_buoyant is False

    def test_ps_not_buoyant(self):
        p = make_particle(polymer=PolymerType.POLYSTYRENE)
        assert p.is_buoyant is False

    def test_nylon_not_buoyant(self):
        p = make_particle(polymer=PolymerType.NYLON)
        assert p.is_buoyant is False


# ---------------------------------------------------------------------------
# MicroplasticParticle — settling_velocity
# ---------------------------------------------------------------------------

class TestSettlingVelocity:
    def test_pe_positive_velocity(self):
        """PE is buoyant — velocity should be positive (rises)."""
        p = make_particle(polymer=PolymerType.POLYETHYLENE)
        assert p.settling_velocity_m_s > 0

    def test_pet_negative_velocity(self):
        """PET is denser than water — velocity should be negative (settles)."""
        p = make_particle(polymer=PolymerType.PET)
        assert p.settling_velocity_m_s < 0

    def test_larger_particle_faster_absolute_velocity(self):
        """Stokes' law: v ∝ d², so larger particle has larger |v|."""
        small = make_particle(polymer=PolymerType.PET, size_um=100.0)
        large = make_particle(polymer=PolymerType.PET, size_um=1000.0)
        assert abs(large.settling_velocity_m_s) > abs(small.settling_velocity_m_s)

    def test_settling_velocity_stokes_formula(self):
        """Verify Stokes' law formula numerically (water - plastic, so negative for dense)."""
        p = make_particle(polymer=PolymerType.PET, size_um=100.0)
        d = 100e-6
        density_diff = 1000 - 1.38 * 1000  # water - plastic (negative)
        expected = density_diff * 9.81 * d ** 2 / (18 * 1e-3)
        assert abs(p.settling_velocity_m_s - expected) < 1e-12


# ---------------------------------------------------------------------------
# WatershedReach
# ---------------------------------------------------------------------------

class TestWatershedReach:
    def test_volume_m3(self):
        r = make_reach(length_km=2.0, width_m=5.0, depth_m=3.0)
        assert r.volume_m3 == pytest.approx(30000.0)

    def test_volume_m3_simple(self):
        r = make_reach(length_km=1.0, width_m=10.0, depth_m=2.0)
        assert r.volume_m3 == pytest.approx(20000.0)

    def test_travel_time_hours(self):
        r = make_reach(length_km=1.0, velocity=1.0)  # 1000 m at 1 m/s = 1000 s
        assert r.travel_time_hours == pytest.approx(1000.0 / 3600.0)

    def test_travel_time_zero_velocity_clamp(self):
        r = make_reach(length_km=1.0, velocity=0.0)
        # clamped to 0.001 m/s
        assert r.travel_time_hours == pytest.approx(1000.0 / 0.001 / 3600.0)

    def test_upstream_reach_ids_default_empty(self):
        r = make_reach()
        assert r.upstream_reach_ids == []

    def test_upstream_reach_ids_set(self):
        r = WatershedReach("r2", "Downstream", 1.0, 10.0, 2.0, 0.5, ["r1"])
        assert r.upstream_reach_ids == ["r1"]


# ---------------------------------------------------------------------------
# TransportModel
# ---------------------------------------------------------------------------

class TestTransportModel:
    def setup_method(self):
        self.model = TransportModel()

    def test_buoyant_fraction(self):
        p = make_particle(polymer=PolymerType.POLYETHYLENE)
        r = make_reach()
        assert self.model.transport_fraction(p, r) == pytest.approx(0.95)

    def test_pp_buoyant_fraction(self):
        p = make_particle(polymer=PolymerType.POLYPROPYLENE)
        r = make_reach()
        assert self.model.transport_fraction(p, r) == pytest.approx(0.95)

    def test_settling_fraction_less_than_one(self):
        p = make_particle(polymer=PolymerType.PET, size_um=500.0)
        r = make_reach(length_km=10.0, depth_m=2.0, velocity=0.1)
        frac = self.model.transport_fraction(p, r)
        assert 0.0 <= frac < 1.0

    def test_settling_fraction_non_negative(self):
        p = make_particle(polymer=PolymerType.PET, size_um=5000.0)
        r = make_reach(length_km=100.0, depth_m=1.0, velocity=0.05)
        frac = self.model.transport_fraction(p, r)
        assert frac >= 0.0

    def test_downstream_load_single_reach(self):
        p = make_particle(polymer=PolymerType.POLYETHYLENE)
        r = make_reach()
        load = self.model.downstream_load(100.0, p, [r])
        assert load == pytest.approx(95.0)

    def test_downstream_load_two_reaches(self):
        p = make_particle(polymer=PolymerType.POLYETHYLENE)
        r1 = make_reach("r1")
        r2 = make_reach("r2")
        load = self.model.downstream_load(100.0, p, [r1, r2])
        assert load == pytest.approx(100.0 * 0.95 * 0.95)

    def test_downstream_load_empty_reaches(self):
        p = make_particle(polymer=PolymerType.POLYETHYLENE)
        load = self.model.downstream_load(50.0, p, [])
        assert load == pytest.approx(50.0)

    def test_downstream_load_decreases_with_settling(self):
        p = make_particle(polymer=PolymerType.PET, size_um=500.0)
        r = make_reach(length_km=10.0, depth_m=1.0, velocity=0.1)
        load = self.model.downstream_load(100.0, p, [r])
        assert load < 100.0


# ---------------------------------------------------------------------------
# FragmentationKinetics
# ---------------------------------------------------------------------------

class TestFragmentationKinetics:
    def setup_method(self):
        self.fk = FragmentationKinetics()

    def test_size_decreases_with_time(self):
        s0 = self.fk.fragment_size(1000.0, 0)
        s1 = self.fk.fragment_size(1000.0, 30)
        assert s1 < s0

    def test_size_decreases_more_with_more_time(self):
        s30 = self.fk.fragment_size(1000.0, 30)
        s60 = self.fk.fragment_size(1000.0, 60)
        assert s60 < s30

    def test_size_minimum_clamp(self):
        s = self.fk.fragment_size(100.0, 100000)
        assert s >= 0.1

    def test_size_at_zero_days(self):
        s = self.fk.fragment_size(500.0, 0)
        assert s == pytest.approx(500.0)

    def test_uv_exposure_increases_degradation(self):
        s_low = self.fk.fragment_size(1000.0, 30, uv_exposure_fraction=0.1)
        s_high = self.fk.fragment_size(1000.0, 30, uv_exposure_fraction=0.9)
        assert s_high < s_low

    def test_generate_daughters_count(self):
        p = make_particle()
        daughters = self.fk.generate_daughters(p, days=30)
        assert len(daughters) == 4

    def test_generate_daughters_ids(self):
        p = make_particle(pid="parent")
        daughters = self.fk.generate_daughters(p)
        ids = [d.particle_id for d in daughters]
        for i in range(4):
            assert f"parent_d{i}" in ids

    def test_generate_daughters_same_polymer(self):
        p = make_particle(polymer=PolymerType.PVC)
        daughters = self.fk.generate_daughters(p)
        for d in daughters:
            assert d.polymer == PolymerType.PVC

    def test_generate_daughters_same_shape(self):
        p = make_particle(shape=ParticleShape.FIBER)
        daughters = self.fk.generate_daughters(p)
        for d in daughters:
            assert d.shape == ParticleShape.FIBER

    def test_generate_daughters_size_smaller(self):
        p = make_particle(size_um=1000.0)
        daughters = self.fk.generate_daughters(p, days=30)
        for d in daughters:
            assert d.size_um < p.size_um

    def test_generate_daughters_mass_quarter(self):
        p = make_particle(mass_ng=4.0)
        daughters = self.fk.generate_daughters(p)
        for d in daughters:
            assert d.mass_ng == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# SourceApportionment
# ---------------------------------------------------------------------------

class TestSourceApportionment:
    def setup_method(self):
        self.sa = SourceApportionment()

    def test_annual_load_laundry(self):
        # 0.25 mg/capita/day × 1000 pop × 365 / 1e6
        expected = 0.25 * 1000 * 365 / 1e6
        assert self.sa.annual_load_kg("laundry", 1000) == pytest.approx(expected)

    def test_annual_load_tire_wear(self):
        expected = 0.12 * 10000 * 365 / 1e6
        assert self.sa.annual_load_kg("tire_wear", 10000) == pytest.approx(expected)

    def test_annual_load_scales_with_population(self):
        load1 = self.sa.annual_load_kg("packaging", 1000)
        load2 = self.sa.annual_load_kg("packaging", 2000)
        assert load2 == pytest.approx(load1 * 2)

    def test_dominant_source_is_agricultural_mulch(self):
        """Agricultural mulch (0.30) is the highest factor."""
        dominant = self.sa.dominant_source(100000)
        assert dominant == "agricultural_mulch"

    def test_dominant_source_consistent_across_populations(self):
        for pop in [1000, 100000, 1_000_000]:
            assert self.sa.dominant_source(pop) == "agricultural_mulch"

    def test_total_load_all_sources(self):
        pop = 10000
        expected = sum(
            self.sa.annual_load_kg(s, pop) for s in self.sa.SOURCE_FACTORS
        )
        assert self.sa.total_load_kg(pop) == pytest.approx(expected)

    def test_total_load_subset(self):
        pop = 10000
        sources = ["laundry", "tire_wear"]
        expected = self.sa.annual_load_kg("laundry", pop) + self.sa.annual_load_kg("tire_wear", pop)
        assert self.sa.total_load_kg(pop, sources) == pytest.approx(expected)

    def test_total_load_positive(self):
        assert self.sa.total_load_kg(50000) > 0


# ---------------------------------------------------------------------------
# EcologicalRiskAssessor
# ---------------------------------------------------------------------------

class TestEcologicalRiskAssessor:
    def setup_method(self):
        self.era = EcologicalRiskAssessor()

    def test_pec_positive(self):
        pec = self.era.predicted_environmental_concentration(100.0, 1.0)
        assert pec > 0

    def test_pec_decreases_with_higher_removal(self):
        pec_low = self.era.predicted_environmental_concentration(100.0, 1.0, removal_pct=50.0)
        pec_high = self.era.predicted_environmental_concentration(100.0, 1.0, removal_pct=90.0)
        assert pec_high < pec_low

    def test_pec_decreases_with_higher_flow(self):
        pec_low_flow = self.era.predicted_environmental_concentration(100.0, 0.1)
        pec_high_flow = self.era.predicted_environmental_concentration(100.0, 10.0)
        assert pec_high_flow < pec_low_flow

    def test_pec_increases_with_load(self):
        pec_small = self.era.predicted_environmental_concentration(10.0, 1.0)
        pec_large = self.era.predicted_environmental_concentration(100.0, 1.0)
        assert pec_large > pec_small

    def test_risk_quotient_calculation(self):
        rq = self.era.risk_quotient(0.5, 0.1)
        assert rq == pytest.approx(5.0)

    def test_risk_quotient_default_pnec(self):
        rq = self.era.risk_quotient(1.0)
        assert rq == pytest.approx(10.0)

    def test_classify_negligible(self):
        assert self.era.classify_risk(0.05) == "NEGLIGIBLE"

    def test_classify_negligible_boundary(self):
        assert self.era.classify_risk(0.09) == "NEGLIGIBLE"

    def test_classify_low(self):
        assert self.era.classify_risk(0.1) == "LOW"

    def test_classify_low_upper(self):
        assert self.era.classify_risk(0.99) == "LOW"

    def test_classify_moderate(self):
        assert self.era.classify_risk(1.0) == "MODERATE"

    def test_classify_moderate_upper(self):
        assert self.era.classify_risk(9.99) == "MODERATE"

    def test_classify_high(self):
        assert self.era.classify_risk(10.0) == "HIGH"

    def test_classify_high_large(self):
        assert self.era.classify_risk(1000.0) == "HIGH"


# ---------------------------------------------------------------------------
# PlasticProperties direct tests
# ---------------------------------------------------------------------------

class TestPlasticProperties:
    def test_pe_density(self):
        assert PlasticProperties.DENSITY["PE"] == pytest.approx(0.95)

    def test_pet_density(self):
        assert PlasticProperties.DENSITY["PET"] == pytest.approx(1.38)

    def test_all_eight_polymers_have_density(self):
        keys = set(PlasticProperties.DENSITY.keys())
        assert {"PE", "PP", "PS", "PET", "PVC", "NYLON", "ACRYLIC", "PC"} == keys

    def test_is_buoyant_pe(self):
        assert PlasticProperties.is_buoyant(PolymerType.POLYETHYLENE) is True

    def test_is_buoyant_pc(self):
        assert PlasticProperties.is_buoyant(PolymerType.POLYCARBONATE) is False
