"""Deterministic tests for the executable research specification, using synthetic data only."""
import json
from dataclasses import replace
from math import exp, nan
from pathlib import Path

import pytest

from docs.project_review import third_pass_reference as ref


@pytest.fixture
def profile():
    return json.loads((Path(ref.__file__).parent / "third_pass_profile.json").read_text(encoding="utf-8"))


@pytest.fixture
def scope():
    return ref.EvidenceContext("field", "zone", 1000, 10, 1500)


def evidence(attribute, value, unit, **changes):
    source, location = {
        "protocol": ("sim_catalog", "field"), "stage": ("sim_scout", "field"),
        "severity": ("sim_scout", "field"), "rain": ("sim_weather", "zone"),
        "humidity": ("sim_weather", "zone"),
    }[attribute]
    base = ref.Evidence(attribute, attribute, value, unit, source, "fixture-1", "checked",
                        location, 1000, 1000, 10)
    if attribute in ("humidity", "rain"):
        base = replace(base, distance_km=0)
    if attribute == "rain":
        base = replace(base, forecast_from=1100, forecast_until=1800)
    return replace(base, **changes)


def core(protocol=True, severity=0.3):
    return (
        evidence("protocol", protocol, "boolean"),
        evidence("stage", "flowering", "category"),
        evidence("severity", severity, "fraction"),
    )


def erp(profile):
    weights = {key: rule["weight"] for key, rule in profile["optional"].items()}
    return ref.ERP(1, tuple(sorted(weights.items())), frozenset(weights), 0, 0)


def partition(profile, action="observe"):
    return (profile["profile_id"], "cohort-1", "tomato", action, 1, profile["scope"]["metric"])


def test_a0_grading_units_source_time_scope_and_conflict(profile, scope):
    a = ref.a0_grade(evidence("rain", 1, "percent"), scope, profile)
    b = ref.a0_grade(evidence("rain", 2, "percent"), scope, profile)
    assert (a.value, b.value) == (0.01, 0.02)
    assert a.score == pytest.approx(0.9)
    assert ref.a0_grade(evidence("severity", 0, "fraction"), scope, profile).value == 0
    for bad in (
        evidence("severity", nan, "fraction"), evidence("severity", True, "fraction"),
        evidence("severity", 2, "fraction"), evidence("severity", 20, "kg"),
        evidence("severity", 0.3, "fraction", available_seq=11),
        evidence("severity", 0.3, "fraction", scope="another_field"),
        evidence("severity", 0.3, "fraction", source="filename_demo"),
        evidence("rain", 2, "percent", forecast_until=1499),
        evidence("rain", 2, "percent", distance_km=None),
    ):
        assert ref.a0_grade(bad, scope, profile).score == 0
    old = evidence("severity", 0.3, "fraction", observed_at=1000 - 43200)
    assert ref.a0_grade(old, scope, profile).score == pytest.approx(0.475)
    extra = evidence("severity", 0.7, "fraction", id="independent_observation")
    assert ref.a0_resolve(core() + (extra,), scope, profile)["severity"].reason == "unresolved_conflict"


def test_fixed_mandatory_gate_and_optional_denominator(profile, scope):
    optional = evidence("rain", 20, "percent")
    facts = ref.a0_resolve(core() + (optional,), scope, profile)
    only_rain = frozenset({"rain"})
    balanced = ref.a1_pathway(facts, {"rain": 0.5, "humidity": 0.5}, only_rain, profile)
    changed = ref.a1_pathway(facts, {"rain": 0.25, "humidity": 0.75}, only_rain, profile)
    assert balanced.optional_score == pytest.approx(0.45)
    assert changed.optional_score == pytest.approx(0.225)
    assert balanced.pathway == "enhanced" and changed.pathway == "basic"
    broken = ref.a0_resolve(core(protocol=False) + (optional,), scope, profile)
    assert ref.a1_pathway(broken, {"rain": 0.5, "humidity": 0.5}, only_rain, profile).pathway == "defer"
    missing = ref.a0_resolve(core()[1:] + (optional,), scope, profile)
    assert ref.a1_pathway(missing, {"rain": 0.5, "humidity": 0.5}, only_rain, profile).pathway == "defer"
    with pytest.raises(ValueError, match="optional mass"):
        ref.a1_pathway(facts, {"rain": 0.5, "humidity": 0.4}, only_rain, profile)


def test_offers_are_cost_aware_bundled_and_hard_gate_first(profile, scope):
    expensive = ref.RecordedDelivery(ref.Offer("one", (("rain", 0.8),), 0.18, 10), (evidence("rain", 2, "percent"),))
    bundle = ref.RecordedDelivery(
        ref.Offer("bundle", (("rain", 0.6), ("humidity", 0.7)), 0.12, 8),
        (evidence("rain", 2, "percent"), evidence("humidity", 40, "percent")),
    )
    result = ref.a1_replay(core(), (expensive, bundle), scope, erp(profile), 0.03, profile)
    assert result.calls == (("bundle", 0.12, 8),)
    assert result.total_cost == pytest.approx(0.15)
    assert result.readiness.pathway == "enhanced"
    blocked = ref.a1_replay(core(False), (bundle,), scope, erp(profile), 0.03, profile)
    assert blocked.calls == () and blocked.readiness.pathway == "defer"


def test_two_distances_and_missing_mask(profile):
    a = (("stage", "flowering"), ("severity", 0.3), ("rain", 0.2), ("humidity", 0.7))
    b = (("stage", "flowering"), ("severity", 0.3), ("rain", 0.4), ("humidity", 0.7))
    light, heavy = {"rain": 0.2, "humidity": 0.8}, {"rain": 0.8, "humidity": 0.2}
    refmask, full = ("stage", "severity"), tuple(key for key, _ in a)
    assert ref.a2_distance2(a, b, refmask, heavy, profile, "reference") == ref.a2_distance2(a, b, refmask, light, profile, "reference")
    assert ref.a2_distance2(a, b, full, heavy, profile, "adie") > ref.a2_distance2(a, b, full, light, profile, "adie")
    with pytest.raises(ValueError, match="incomplete shared context"):
        ref.a2_distance2(a, b[:-1], full, light, profile, "adie")


def test_neighbor_replacement_prior_and_sparse_fallback(profile):
    geo = profile["geometry"]
    geo.update(k=1, min_groups=1, min_weight=0.01, prior_strength=2)
    bucket = partition(profile)
    query = (("stage", "vegetative"), ("severity", 0.5))
    distant = ref.Case("older", 1, 1, "g1", bucket, (("stage", "vegetative"), ("severity", 0.8)), 90, 0)
    near = ref.Case("newer", 1, 2, "g2", bucket, query, 30, 0)
    weights = dict(erp(profile).weights)
    old = ref.a3_estimate(query, (near, distant), 1, bucket, weights, 60, profile)
    new = ref.a3_estimate(query, (near, distant), 2, bucket, weights, 60, profile)
    assert old.neighbors == ("older",) and new.neighbors == ("newer",)
    assert new.mean == 50
    assert old.mean > 60
    assert ref.a3_estimate((("severity", 0.2),), (near,), 2, bucket, weights, 60, profile).reason == "missing_reference_context"
    assert ref.a3_prior((near, distant), 2, bucket, profile) is None
    geo["min_prior_groups"] = 2
    repeated = replace(distant, episode="repeat", seq=3, y=70)
    assert ref.a3_prior((near, distant, repeated), 3, bucket, profile) == 55


def test_basic_enhanced_acceptance_and_ranker_safety(profile, scope):
    init = core()
    priors = {partition(profile): 80}
    trace, _, action, _, _ = ref.a0_to_a3(init, (), scope, "cohort-1", (), 0, priors, erp(profile), 0, profile)
    assert trace.readiness.pathway == "basic" and action == "observe"
    rain = evidence("rain", 75, "percent")
    facts = ref.a0_resolve(init + (rain,), scope, profile)
    ready = ref.a1_pathway(facts, dict(erp(profile).weights), erp(profile).included, profile)
    estimate = ref.Estimate(99, 4, 4, 4, ("r",), "supported")
    action, blocked = ref.a3_rank(ready, facts, {"simulated_rain_sensitive_option": estimate}, profile)
    assert action is None and blocked["simulated_rain_sensitive_option"] == "contraindication"
    facts = ref.a0_resolve(init + (evidence("rain", 10, "percent"),), scope, profile)
    action, blocked = ref.a3_rank(ready, facts, {"simulated_rain_sensitive_option": replace(estimate, reason="prior_only")}, profile)
    assert action is None and blocked["simulated_rain_sensitive_option"] == "enhanced_needs_supported_history"
    action, _ = ref.a3_rank(ready, facts, {"simulated_rain_sensitive_option": estimate}, profile)
    assert action == "simulated_rain_sensitive_option"


def test_acer_retry_revisions_permissions_and_independent_r_eligibility(profile):
    metric = profile["scope"]["metric"]
    decision = ref.Decision("d", partition(profile), "cohort-1", "g1",
                            (("stage", "vegetative"), ("severity", 0.5)), 0, 1000, 1, metric, 70, 65)
    executed = ref.Execution("e", "d", "performed", "observe", 1, 1001, True)
    measured = ref.Outcome("o1", "e", metric, 1, 605801, 80, "percent", "blinded_sim_day7", True)
    ledger = ref.OfflineLedger()
    first = ledger.a4_record("request-1", decision, executed, measured, 605802, 1, profile)
    assert first.eligible and first.deviation_live == 10 and first.deviation_ref == 15
    assert ledger.a4_record("request-1", decision, executed, measured, 700000, 9, profile) == first
    assert ledger.a4_record("alias", decision, executed, measured, 700000, 9, profile) == first
    with pytest.raises(ValueError, match="immutable_decision_execution_lineage"):
        ledger.a4_record("new-execution", decision, replace(executed, id="different"),
                         replace(measured, id="new-id", execution_id="different"), 700000, 9, profile)
    with pytest.raises(ValueError, match="idempotency_conflict"):
        ledger.a4_record("alias", decision, executed, replace(measured, y=90), 700000, 9, profile)
    cleared = replace(measured, id="o2", revision=2, permission=False)
    assert not ledger.a4_record("correction", decision, executed, cleared, 700000, 2, profile).eligible
    assert len(ref.visible_cases(ledger.cases("cohort-1"), 1)) == 1
    assert ref.visible_cases(ledger.cases("cohort-1"), 2) == ()
    assert ledger.cases("other-cohort") == ()


def test_cnda_independent_groups_variance_and_late_arrivals(profile):
    group_count = 12
    topic = partition(profile)
    anchor = ref.Case("anchor", 1, 20, "anchor-group", topic, (("stage", "vegetative"), ("severity", 0.5)), 70, 0)
    audit = tuple(
        ref.Case(f"e{i}", 1, i + 1, f"g{i}", topic, (*anchor.context, ("rain", i / group_count)), 70, float(i))
        for i in range(group_count)
    )
    approved = ref.a5_screen(anchor, "rain", audit, profile)
    assert approved.supported and approved.rho == pytest.approx(1)
    assert not ref.a5_screen(anchor, "rain", tuple(replace(case, group="same-farm") for case in audit), profile).supported
    assert not ref.a5_screen(anchor, "rain", tuple(replace(case, seq=30+i) for i, case in enumerate(audit)), profile).supported
    assert not ref.a5_screen(anchor, "rain", tuple(replace(case, residual_ref=0) for case in audit), profile).supported


def test_transfer_mass_hysteresis_and_promotion_signs(profile):
    start = erp(profile)
    candidate = ref.a6_transfer(start, "rain", "humidity", profile)
    assert dict(candidate.weights) == pytest.approx({"rain": 0.55, "humidity": 0.45})
    assert sum(dict(candidate.weights).values()) == pytest.approx(1)
    assert candidate.spent == pytest.approx(0.05)
    assert ref.a6_transfer(candidate, "rain", "humidity", profile) == candidate
    limited = ref.ERP(3, (("rain", 0.94), ("humidity", 0.06)), frozenset({"rain"}), 0.09, 0)
    bounded = ref.a6_transfer(limited, "rain", "humidity", profile)
    assert dict(bounded.weights) == pytest.approx({"rain": 0.95, "humidity": 0.05})
    assert bounded.spent == pytest.approx(0.10)
    assert ref.a1_inclusion({"rain": 0.12, "humidity": 0.88}, frozenset({"rain"}), profile) == {"rain", "humidity"}
    assert ref.a1_inclusion({"rain": 0.12, "humidity": 0.88}, frozenset(), profile) == {"humidity"}
    assert ref.information_gain(100, 80, 100, 0.1, 0.2, profile) == pytest.approx(0.175)
    assert ref.policy_utility(80, 0.2, 0.1, 0.1, profile) == pytest.approx(0.7)

    # Large positive synthetic effects exercise promotion. They are assertions, not measured results.
    d = ref.Block(1, 2, frozenset({"discovery"}))
    c = ref.Block(3, 4, frozenset(f"c{i}" for i in range(400)))
    p = ref.Block(5, 6, frozenset(f"p{i}" for i in range(400)))
    assoc = ref.Association(0.9, ("discovery",), 1, True)
    cg = {g: 0.6 for g in c.groups}
    ug = {g: 0.6 for g in p.groups}
    og = {g: 0.6 for g in p.groups}

    def status(**kw):
        args = dict(active=start, expected_parent=1, receiver="rain", donor="humidity", candidate=candidate,
                    association=assoc, discovery=d, confirmation=c, promotion=p, confirmation_gain=cg,
                    utility_gain=ug, outcome_gain=og, violations=0, profile=profile)
        return ref.a6_promote(**(args | kw))

    assert status() == (candidate, "promoted_offline")
    assert status(expected_parent=0)[1] == "stale_parent"
    assert status(promotion=replace(p, groups=c.groups))[1] == "insufficient_independence"
    assert status(violations=1)[1] == "promotion_gates_failed"
    assert status(confirmation_gain={key: -value for key, value in cg.items()})[1] == "information_value_unconfirmed"
    assert ref.paired_lower({"one": 1.0}, -1, 1, 0.05, 1, 8) is None

    attempt = dict(active=start, expected_parent=1, receiver="rain", donor="humidity", candidate=candidate,
                   association=assoc, discovery=d, confirmation=c, promotion=p, confirmation_gain=cg,
                   utility_gain=ug, outcome_gain=og, violations=1, profile=profile)
    epoch = ref.PromotionEpoch()
    assert epoch.evaluate("first", **attempt)[1] == "promotion_gates_failed"
    assert epoch.evaluate("first", **attempt)[1] == "promotion_gates_failed"
    with pytest.raises(ValueError, match="promotion_attempt_conflict"):
        epoch.evaluate("first", **(attempt | {"violations": 0}))
    assert epoch.evaluate("second", **(attempt | {"violations": 0}))[1] == "attempt_budget_exhausted"
