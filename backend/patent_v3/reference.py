"""A0–A6 computational core for the synthetic §7.22 profile. No external providers or database side effects."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from math import atan2, cos, exp, fsum, isclose, isfinite, log, radians, sin, sqrt
from threading import Lock
import time

try:
    import numpy as np
    from sklearn.neighbors import BallTree
    HAS_BALLTREE = True
except ImportError:
    np = None
    BallTree = None
    HAS_BALLTREE = False

STAGES = ("vegetative", "flowering", "fruiting")
EPSILON = 1e-12


def haversine_km(lat1: float | None, lon1: float | None, lat2: float | None, lon2: float | None) -> float | None:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    if None in (lat1, lon1, lat2, lon2):
        return None
    if not all(isinstance(v, (int, float)) and isfinite(v) for v in (lat1, lon1, lat2, lon2)):
        return None
    r_earth = 6371.0
    phi1, phi2 = radians(float(lat1)), radians(float(lat2))
    d_phi = radians(float(lat2) - float(lat1))
    d_lam = radians(float(lon2) - float(lon1))
    a = sin(d_phi / 2.0) ** 2 + cos(phi1) * cos(phi2) * sin(d_lam / 2.0) ** 2
    return 2.0 * r_earth * atan2(sqrt(a), sqrt(max(0.0, 1.0 - a)))


def scale_continuous(value: float, x_min: float, x_max: float) -> float:
    """Scale a continuous feature into [0, 1] using fixed versioned bounds (§7.5)."""
    if not isfinite(value) or not isfinite(x_min) or not isfinite(x_max) or x_max <= x_min:
        raise ValueError("invalid_scaling_bounds")
    return max(0.0, min(1.0, (float(value) - float(x_min)) / (float(x_max) - float(x_min))))


@dataclass(frozen=True)
class Evidence:
    id: str
    attribute: str
    value: float | str | bool
    unit: str
    source: str
    source_version: str
    tier: str
    scope: str
    observed_at: int
    available_at: int
    available_seq: int
    distance_km: float | None = None
    forecast_from: int | None = None
    forecast_until: int | None = None
    latitude: float | None = None
    longitude: float | None = None
    model_confidence: float | None = None
    payload_bytes: int = 0


@dataclass(frozen=True)
class EvidenceContext:
    field: str
    zone: str
    cutoff: int
    watermark: int
    target_at: int
    latitude: float | None = None
    longitude: float | None = None


@dataclass(frozen=True)
class Fact:
    value: float | str | bool | None
    score: float
    evidence_ids: tuple[str, ...]
    reason: str
    components: tuple[tuple[str, float], ...] = ()


def a0_grade(item: Evidence, scope: EvidenceContext, profile: dict) -> Fact:
    rule = profile["core"].get(item.attribute) or profile["optional"].get(item.attribute)
    source = profile["sources"].get(item.source)

    def invalid(reason):
        return Fact(None, 0.0, (item.id,), reason)

    if not rule or not source or not item.source_version or item.attribute not in source["attributes"]:
        return invalid("unknown_or_unapproved_source")
    expected_scope = scope.field if source["scope_kind"] == "field" else scope.zone
    if item.scope != expected_scope:
        return invalid("scope_mismatch")
    if (any(type(x) is not int for x in (item.observed_at, item.available_at, item.available_seq,
                                          scope.cutoff, scope.watermark, scope.target_at))
        or not (0 <= item.observed_at <= item.available_at <= scope.cutoff
                and 0 < item.available_seq <= scope.watermark)):
        return invalid("not_available_as_of_cutoff")
    if item.attribute == "rain":
        if not (item.forecast_from is not None and item.forecast_until is not None
                and item.observed_at <= item.forecast_from <= scope.target_at <= item.forecast_until):
            return invalid("outside_forecast_window")
    elif item.forecast_from is not None or item.forecast_until is not None:
        return invalid("observation_has_forecast_fields")

    value = item.value
    if item.attribute in ("severity", "rain", "humidity", "soil_moisture") or rule.get("numeric"):
        if type(value) not in (int, float) or not isfinite(value):
            return invalid("invalid_value_or_unit")
        if item.unit in ("fraction", "percent"):
            value = value / 100 if item.unit == "percent" else float(value)
        elif rule.get("x_min") is not None and rule.get("x_max") is not None and item.unit == rule.get("unit"):
            value = scale_continuous(value, rule["x_min"], rule["x_max"])
        else:
            return invalid("invalid_value_or_unit")
        if not 0 <= value <= 1:
            return invalid("outside_domain")
    elif item.attribute == "stage":
        if item.unit != "category" or value not in STAGES:
            return invalid("unknown_stage")
    elif item.attribute == "protocol":
        if item.unit != "boolean" or type(value) is not bool:
            return invalid("invalid_protocol_flag")
    age = scope.cutoff - item.observed_at
    max_age = rule["max_age"]
    # Timestamped protocol checks are valid until expiry rather than decayed.
    age_factor = float(age < max_age) if item.attribute == "protocol" else max(0, 1 - age / max_age)
    spatial_factor = 1.0
    if "max_distance" in rule:
        distance = item.distance_km if item.distance_km is not None else haversine_km(
            scope.latitude, scope.longitude, item.latitude, item.longitude
        )
        if distance is None or not isfinite(distance) or not 0 <= distance < rule["max_distance"]:
            return invalid("unknown_or_outside_distance")
        spatial_factor = 1 - distance / rule["max_distance"]
    q_raw, reliability = profile["quality_tiers"].get(item.tier, 0), source["reliability"]
    if item.model_confidence is not None:
        if type(item.model_confidence) not in (int, float) or not isfinite(item.model_confidence) or not 0 <= item.model_confidence <= 1:
            return invalid("invalid_model_confidence")
        quality = max(0.0, min(1.0, q_raw * float(item.model_confidence)))
    else:
        quality = q_raw
    score = quality * reliability * age_factor * spatial_factor
    components = (("quality", quality), ("reliability", reliability),
                  ("temporal", age_factor), ("spatial", spatial_factor))
    return Fact(value, score, (item.id,), "accepted", components) if score > 0 else invalid("expired_or_invalid_quality")


def a0_resolve(items: tuple[Evidence, ...], scope: EvidenceContext, profile: dict) -> dict[str, Fact]:
    graded: dict[str, list[tuple[Evidence, Fact]]] = {}
    for item in items:
        graded.setdefault(item.attribute, []).append((item, a0_grade(item, scope, profile)))
    facts = {}
    for attribute, candidates in graded.items():
        ids = tuple(sorted(item.id for item, _ in candidates))
        valid = [(item, fact) for item, fact in candidates if fact.value is not None]
        if not valid:
            facts[attribute] = Fact(None, 0, ids, "no_valid_evidence")
            continue
        item, best = min(valid, key=lambda pair: (-pair[1].score, -pair[0].observed_at, pair[0].id))
        numeric = isinstance(best.value, (int, float)) and type(best.value) is not bool
        conflicts = any(
            abs(float(fact.value) - float(best.value)) > 0.10 + EPSILON if numeric else fact.value != best.value
            for _, fact in valid
        )
        facts[attribute] = (Fact(None, 0, ids, "unresolved_conflict") if conflicts else
                            Fact(best.value, best.score, (item.id,), "accepted", best.components))
    return facts


def a1_inclusion(weights: dict[str, float], previous: frozenset[str], profile: dict) -> frozenset[str]:
    acquisition = profile["acquisition"]
    return frozenset(key for key, w in weights.items() if w >= acquisition[
        "floor_exit" if key in previous else "floor_enter"
    ])


@dataclass(frozen=True)
class Readiness:
    pathway: str
    core_score: float
    optional_score: float | None
    missing_core: tuple[str, ...]
    usable_optional: frozenset[str]


def a1_pathway(facts: dict[str, Fact], weights: dict[str, float],
               included: frozenset[str], profile: dict) -> Readiness:
    if (set(weights) != set(profile["optional"]) or
        any(not isfinite(w) or w < 0 for w in weights.values()) or
        (weights and not isclose(fsum(weights.values()), 1, rel_tol=0, abs_tol=EPSILON))):
        raise ValueError("invalid fixed optional mass")
    empty = Fact(None, 0, (), "missing")
    score = fsum(rule["weight"] * facts.get(key, empty).score for key, rule in profile["core"].items())
    missing = tuple(key for key, rule in profile["core"].items()
                    if facts.get(key, empty).score + EPSILON < rule["min_score"])
    usable = frozenset(key for key, rule in profile["optional"].items()
                       if key in included and facts.get(key, empty).score >= rule["min_context_score"])
    optional_score = fsum(weights[key] * facts[key].score for key in usable) if weights else None
    if missing or score < profile["core_threshold"] or ("protocol" in profile["core"] and facts.get("protocol", empty).value is not True):
        path = "defer"
    elif (optional_score is not None and len(usable) >= profile["optional_min_count"]
          and optional_score >= profile["optional_threshold"]):
        path = "enhanced"
    else:
        path = "basic"
    return Readiness(path, score, optional_score, missing, usable)


@dataclass(frozen=True)
class Offer:
    id: str
    # Each item is (attribute, expected nonnegative improvement in operational evidence score).
    gains: tuple[tuple[str, float], ...]
    cost: float
    seconds: int
    bytes_estimate: int = 0
    cached: bool = False
    failed: bool = False


def a1_next_offer(offers: tuple[Offer, ...], enabled: frozenset[str], weights: dict[str, float],
                  tried: frozenset[str], budget: float, seconds: int) -> Offer | None:
    ranked = []
    for offer in offers:
        if offer.id in tried or not (0 < offer.cost <= budget and 0 <= offer.seconds <= seconds):
            continue
        gain = fsum(weights[key] * value for key, value in offer.gains if key in enabled)
        if gain > 0:
            ranked.append((-gain / offer.cost, offer.id, offer))
    return min(ranked, key=lambda option: (option[0], option[1]))[2] if ranked else None


@dataclass(frozen=True)
class RecordedDelivery:
    offer: Offer
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class AcquisitionTrace:
    readiness: Readiness
    calls: tuple[tuple[str, float, int], ...]
    total_cost: float
    selected_facts: tuple[tuple[str, Fact], ...]
    suppressed_attributes: tuple[str, ...] = ()
    provider_stats: tuple[tuple[str, int | float], ...] = ()


def a1_replay(initial: tuple[Evidence, ...], deliveries: tuple[RecordedDelivery, ...],
              scope: EvidenceContext, erp: ERP, initial_cost: float, profile: dict) -> AcquisitionTrace:
    """Replay authorized offer deliveries. The simulation oracle and audit-only records are separate."""
    started = time.perf_counter()
    cfg = profile["acquisition"]
    if not 0 <= initial_cost <= cfg["budget"]:
        raise ValueError("invalid_pre_acquisition_cost")
    by_id = {delivery.offer.id: delivery for delivery in deliveries}
    if len(by_id) != len(deliveries):
        raise ValueError("duplicate_provider_offer")
    ids: dict[str, Evidence] = {}
    for item in (*initial, *(record for delivery in deliveries for record in delivery.evidence)):
        if not item.id or (item.id in ids and ids[item.id] != item):
            raise ValueError("conflicting_evidence_id")
        ids[item.id] = item
    allowed = set(profile["optional"]) | set(profile["core"])
    indispensable = frozenset(req for action in profile["actions"] for req in action["requires"]
                              if req in profile["optional"])
    included = erp.included | indispensable
    suppressed = tuple(sorted(set(profile["optional"]) - included))
    for delivery in deliveries:
        gains = dict(delivery.offer.gains)
        if (len(gains) != len(delivery.offer.gains) or not set(gains).issubset(allowed)
            or any(not isfinite(gain) or not 0 <= gain <= 1 for gain in gains.values())):
            raise ValueError("invalid_offer_gain")
        if (not delivery.offer.id or not isfinite(delivery.offer.cost) or delivery.offer.cost <= 0
            or type(delivery.offer.seconds) is not int or delivery.offer.seconds < 0):
            raise ValueError("invalid_offer_cost_or_duration")
        if any(item.attribute not in gains for item in delivery.evidence):
            raise ValueError("delivery_outside_offer")
    evidence = tuple(dict.fromkeys(initial))
    weights = dict(erp.weights)
    facts = a0_resolve(evidence, scope, profile)
    readiness = a1_pathway(facts, weights, included, profile)
    spent, seconds, calls = initial_cost, cfg["deadline_seconds"], []
    success_calls = 0
    failed_calls = 0
    cache_hits = 0
    bytes_transferred = sum(int(item.payload_bytes or 0) for item in initial)
    for _ in range(cfg["max_calls"]):
        if readiness.pathway == "defer":
            eligible = frozenset(readiness.missing_core or profile["core"])
            scoring_weights = {key: rule["weight"] for key, rule in profile["core"].items()}
        else:
            eligible = included - readiness.usable_optional
            scoring_weights = weights
        offer = a1_next_offer(tuple(item.offer for item in deliveries), eligible, scoring_weights,
                              frozenset(name for name, _, _ in calls), cfg["budget"] - spent, seconds)
        if offer is None:
            break
        calls.append((offer.id, offer.cost, offer.seconds))
        spent += offer.cost
        seconds -= offer.seconds
        delivery = by_id[offer.id]
        admitted_items = tuple(item for item in delivery.evidence
                               if item.attribute in included or item.attribute in profile["core"])
        if offer.failed or not admitted_items:
            failed_calls += 1
        else:
            success_calls += 1
        if offer.cached:
            cache_hits += 1
        bytes_transferred += offer.bytes_estimate or sum(int(item.payload_bytes or 0) for item in admitted_items)
        evidence = tuple(dict.fromkeys((*evidence, *admitted_items)))
        facts = a0_resolve(evidence, scope, profile)
        readiness = a1_pathway(facts, weights, included, profile)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 4)
    stats = (
        ("total_calls", len(calls)),
        ("success_calls", success_calls),
        ("failed_calls", failed_calls),
        ("cache_hits", cache_hits),
        ("bytes_transferred", bytes_transferred),
        ("suppressed_count", len(suppressed)),
        ("processing_ms", elapsed_ms),
    )
    return AcquisitionTrace(readiness, tuple(calls), spent, tuple(sorted(facts.items())), suppressed, stats)


Context = tuple[tuple[str, str | float], ...]


def a2_context(facts: dict[str, Fact], readiness: Readiness, profile: dict) -> Context:
    keys = tuple(profile["geometry"]["reference"]) + tuple(sorted(readiness.usable_optional))
    if readiness.pathway == "defer":
        return ()
    return tuple((key, facts[key].value) for key in keys)


def _normalized_mask_weights(mask: tuple[str, ...], weights: dict[str, float], profile: dict, mode: str) -> dict[str, float]:
    geometry = profile["geometry"]
    if mode not in ("reference", "adie") or (mode == "reference" and mask != tuple(geometry["reference"])):
        raise ValueError("invalid metric or reference mask")
    base_mass = fsum(geometry["base_weights"][key] for key in mask)
    if len(set(mask)) != len(mask) or not isfinite(base_mass) or base_mass <= 0:
        raise ValueError("invalid geometry mass")
    base = {key: geometry["base_weights"][key] / base_mass for key in mask}
    erp_mass = fsum(weights.get(key, 0) for key in mask)
    eta = geometry["eta"] if mode == "adie" and erp_mass > 0 else 0
    return {
        key: ((1 - eta) * base[key] + (eta * weights.get(key, 0) / erp_mass if eta else 0))
        for key in mask
    }


def a2_distance2(left: Context, right: Context, mask: tuple[str, ...],
                 weights: dict[str, float], profile: dict, mode: str) -> float:
    a, b = dict(left), dict(right)
    if not mask or not all(key in a and key in b for key in mask):
        raise ValueError("incomplete shared context")
    combined = _normalized_mask_weights(mask, weights, profile, mode)
    return fsum(
        combined[key] * (float(a[key] != b[key]) if key == "stage" else (float(a[key]) - float(b[key])) ** 2)
        for key in mask
    )


@dataclass(frozen=True)
class Case:
    episode: str
    revision: int
    seq: int
    group: str
    partition: tuple[str, str, str, str, int, str]
    context: Context
    y: float
    residual_ref: float | None
    eligible: bool = True
    quality: float = 1.0


def visible_cases(cases: tuple[Case, ...], cutoff: int) -> tuple[Case, ...]:
    active = {}
    for case in sorted(cases, key=lambda item: item.seq):
        if case.seq <= cutoff:
            active[case.episode] = case
    return tuple(case for case in active.values() if case.eligible)


class HistoricalContextIndex:
    """Versioned multidimensional BallTree index over compatible historical cases (§7.14, Claim 15)."""

    def __init__(self, cases: tuple[Case, ...], mask: tuple[str, ...], weights: dict[str, float],
                 profile: dict, mode: str, *, metric_version: str = "", erp_version: int = 1, cutoff: int = 0):
        self.mask = tuple(mask)
        self.mode = mode
        self.metric_version = metric_version
        self.erp_version = erp_version
        self.cutoff = cutoff
        self.combined_weights = _normalized_mask_weights(self.mask, weights, profile, mode)
        self.weights_digest = sha256(dumps(self.combined_weights, sort_keys=True).encode()).hexdigest()[:16]
        self.cases = tuple(case for case in cases if set(self.mask).issubset(dict(case.context)))
        self.stage_vocab = tuple(sorted({
            str(dict(case.context).get("stage", ""))
            for case in self.cases
        } | set(STAGES)))
        self.tree = None
        self.matrix = None
        self.backend = "exact_linear"
        if HAS_BALLTREE and np is not None and len(self.cases) >= 8:
            rows = [self._encode(dict(case.context)) for case in self.cases]
            self.matrix = np.asarray(rows, dtype=np.float64)
            self.tree = BallTree(self.matrix, leaf_size=16, metric="euclidean")
            self.backend = "sklearn_balltree"

    def _encode(self, ctx: dict[str, str | float]) -> list[float]:
        vec: list[float] = []
        for key in self.mask:
            w = self.combined_weights[key]
            if key == "stage":
                scale = sqrt(w / 2.0) if w > 0 else 0.0
                val = str(ctx[key])
                for s in self.stage_vocab:
                    vec.append(scale if val == s else 0.0)
            else:
                vec.append(sqrt(w) * float(ctx[key]))
        return vec

    def is_valid_for(self, mask: tuple[str, ...], weights: dict[str, float], profile: dict, mode: str, cutoff: int) -> bool:
        if self.mask != tuple(mask) or self.mode != mode or self.cutoff != cutoff:
            return False
        candidate_weights = _normalized_mask_weights(tuple(mask), weights, profile, mode)
        digest = sha256(dumps(candidate_weights, sort_keys=True).encode()).hexdigest()[:16]
        return digest == self.weights_digest

    def query(self, query_ctx: Context, radius: float, k: int) -> list[tuple[float, int, str, Case]]:
        if not self.cases:
            return []
        radius2 = radius ** 2
        if self.tree is not None and np is not None:
            q_vec = np.asarray([self._encode(dict(query_ctx))], dtype=np.float64)
            idxs = self.tree.query_radius(q_vec, r=radius + 1e-9)[0]
            # Exact distance reranking on the BallTree candidate set for deterministic tie-breaking.
            ranked = []
            q_map = dict(query_ctx)
            for idx in idxs:
                case = self.cases[int(idx)]
                c_map = dict(case.context)
                d2 = fsum(
                    self.combined_weights[key] * (
                        float(q_map[key] != c_map[key]) if key == "stage" else (float(q_map[key]) - float(c_map[key])) ** 2
                    )
                    for key in self.mask
                )
                if d2 <= radius2:
                    ranked.append((d2, case.seq, case.episode, case))
            return sorted(ranked, key=lambda row: row[:3])[:k]
        q_map = dict(query_ctx)
        ranked = []
        for case in self.cases:
            c_map = dict(case.context)
            d2 = fsum(
                self.combined_weights[key] * (
                    float(q_map[key] != c_map[key]) if key == "stage" else (float(q_map[key]) - float(c_map[key])) ** 2
                )
                for key in self.mask
            )
            if d2 <= radius2:
                ranked.append((d2, case.seq, case.episode, case))
        return sorted(ranked, key=lambda row: row[:3])[:k]


_INDEX_CACHE: OrderedDict[tuple, HistoricalContextIndex] = OrderedDict()
_INDEX_CACHE_LOCK = Lock()
_MAX_INDEX_CACHE = 64


def get_or_build_index(cases: tuple[Case, ...], mask: tuple[str, ...], weights: dict[str, float],
                       profile: dict, mode: str, *, metric_version: str = "", erp_version: int = 1,
                       cutoff: int = 0) -> HistoricalContextIndex:
    """Return a cached HistoricalContextIndex when cases, mask, cutoff, and ERP weights match."""
    combined = _normalized_mask_weights(tuple(mask), weights, profile, mode)
    weights_digest = sha256(dumps(combined, sort_keys=True).encode()).hexdigest()[:16]
    cases_key = tuple((c.episode, c.revision, c.seq, c.eligible, len(c.context), c.residual_ref) for c in cases)
    cache_key = (cases_key, tuple(mask), weights_digest, mode, metric_version, cutoff)
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(cache_key)
        if cached is not None:
            _INDEX_CACHE.move_to_end(cache_key)
            return cached
    built = HistoricalContextIndex(
        cases, mask, weights, profile, mode,
        metric_version=metric_version, erp_version=erp_version, cutoff=cutoff,
    )
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE[cache_key] = built
        _INDEX_CACHE.move_to_end(cache_key)
        while len(_INDEX_CACHE) > _MAX_INDEX_CACHE:
            _INDEX_CACHE.popitem(last=False)
    return built


def r_incremental_update(mu: float, weight_mass: float, u_new: float, y_new: float, prior_strength: float) -> float:
    """Incrementally update a context-dependent relationship estimate when no neighbor is evicted (§7.11)."""
    denom = prior_strength + weight_mass + u_new
    if denom <= 0:
        return mu
    return mu + (u_new / denom) * (y_new - mu)


def a3_prior(cases: tuple[Case, ...], cutoff: int, partition: tuple, profile: dict) -> float | None:
    groups = {}
    for case in visible_cases(cases, cutoff):
        if case.partition == partition:
            groups.setdefault(case.group, []).append(case.y)
    if len(groups) < profile["geometry"]["min_prior_groups"]:
        return None
    return fsum(fsum(values) / len(values) for values in groups.values()) / len(groups)


@dataclass(frozen=True)
class Estimate:
    mean: float | None
    mass: float
    weight_count: float
    groups: int
    neighbors: tuple[str, ...]
    reason: str
    contributions: tuple[tuple[str, float], ...] = ()


def a3_estimate(query: Context, cases: tuple[Case, ...], cutoff: int, partition: tuple,
                weights: dict[str, float], prior: float | None, profile: dict, *, mode: str = "adie",
                index: HistoricalContextIndex | None = None) -> Estimate:
    geometry = profile["geometry"]
    candidates = tuple(case for case in visible_cases(cases, cutoff) if case.partition == partition)
    core = tuple(geometry["reference"])
    full = core if mode == "reference" else tuple(key for key, _ in query)
    if mode not in ("adie", "reference"):
        raise ValueError("invalid_estimator_mode")
    if not set(core).issubset(dict(query)):
        return Estimate(None, 0, 0, 0, (), "missing_reference_context")
    if prior is not None and (type(prior) not in (int, float) or not isfinite(prior)
                              or not profile["metric"]["lower"] <= prior <= profile["metric"]["upper"]):
        raise ValueError("invalid_prior")
    last = Estimate(prior, 0, 0, 0, (), "prior_only" if prior is not None else "no_prior")
    for mask in dict.fromkeys((full, core)):
        active_index = index if (index is not None and index.is_valid_for(mask, weights, profile, mode, cutoff)) else get_or_build_index(
            candidates, mask, weights, profile, mode, metric_version=profile["scope"]["metric"], cutoff=cutoff,
        )
        neighbors = active_index.query(query, geometry["radius"], geometry["k"])
        sigma = geometry.get("sigma_ref", geometry["sigma"]) if mode == "reference" else geometry["sigma"]
        raw = [(exp(-distance / (2 * sigma ** 2)) * case.quality, case)
               for distance, _, _, case in neighbors if 0 < case.quality <= 1]
        groups = {case.group for _, case in raw}
        totals = {group: fsum(w for w, case in raw if case.group == group) for group in groups}
        weighted = [(w * min(1, geometry["group_cap"] / totals[case.group]), case) for w, case in raw]
        mass = fsum(w for w, _ in weighted)
        weight_count = mass**2 / fsum(w**2 for w, _ in weighted) if mass else 0
        ids = tuple(case.episode for _, case in weighted)
        contributions = tuple((case.episode, w) for w, case in weighted)
        supported = mass >= geometry["min_weight"] and len(groups) >= geometry["min_groups"]
        if supported:
            strength = geometry["prior_strength"] if prior is not None else 0
            mean = (strength * (prior or 0) + fsum(w * case.y for w, case in weighted)) / (strength + mass)
            return Estimate(mean, mass, weight_count, len(groups), ids, "supported", contributions)
        last = Estimate(prior, mass, weight_count, len(groups), ids, last.reason, contributions)
    return last


def a3_candidate_score(action: dict, estimate: Estimate, profile: dict) -> dict[str, float] | None:
    """Return independently scaled score terms, or no score if a required term is invalid."""
    if estimate.mean is None or not isfinite(estimate.mean):
        return None
    risk, cost = action.get("risk"), action.get("action_cost")
    if any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for v in (risk, cost)):
        return None
    metric = profile["metric"]
    span = metric["upper"] - metric["lower"]
    if not span > 0 or not metric["lower"] <= estimate.mean <= metric["upper"]:
        return None
    # A transparent support penalty, not a prediction interval or calibrated confidence.
    uncertainty = min(1.0, 1 / sqrt(estimate.weight_count)) if estimate.reason == "supported" and estimate.weight_count > 0 else 1.0
    normalized = (estimate.mean - metric["lower"]) / span
    cfg = profile["decision"]
    score = (normalized - cfg["risk_coefficient"] * risk - cfg["action_cost_coefficient"] * cost
             - cfg.get("uncertainty_coefficient", 0.0) * uncertainty)
    return {"utility":normalized, "risk":risk, "cost":cost, "uncertainty":uncertainty, "score":score}


def a3_rank(readiness: Readiness, facts: dict[str, Fact], estimates: dict[str, Estimate],
            profile: dict) -> tuple[str | None, dict[str, str]]:
    excluded, ranked = {}, []
    for action in profile["actions"]:
        action_id = action["id"]
        if readiness.pathway == "defer":
            excluded[action_id] = "mandatory_evidence_blocked"
        elif action["path"] == "enhanced" and readiness.pathway != "enhanced":
            excluded[action_id] = "enhanced_gate_blocked"
        elif facts["stage"].value not in action["stages"]:
            excluded[action_id] = "stage_ineligible"
        elif not set(action["requires"]).issubset(readiness.usable_optional):
            excluded[action_id] = "required_optional_fact_missing"
        elif any(float(facts[key.removeprefix("max_")].value) > limit
                 for key, limit in action.items() if key.startswith("max_")):
            excluded[action_id] = "contraindication"
        elif action_id not in estimates or estimates[action_id].mean is None:
            excluded[action_id] = "no_outcome_estimate"
        elif action["path"] == "enhanced" and estimates[action_id].reason != "supported":
            excluded[action_id] = "enhanced_needs_supported_history"
        else:
            terms = a3_candidate_score(action, estimates[action_id], profile)
            if terms is None:
                excluded[action_id] = "invalid_required_utility_component"
                continue
            score = terms["score"]
            if score < profile["decision"]["reserve"]:
                excluded[action_id] = "below_reserve"
            else:
                ranked.append((-score, action["risk"], action["action_cost"], action_id))
    return (min(ranked)[3] if ranked else None), excluded


Partition = tuple[str, str, str, str, int, str]


@dataclass(frozen=True)
class Decision:
    id: str
    partition: Partition
    scope: str
    group: str
    context: Context
    history_cutoff: int
    decided_at: int
    erp_version: int
    metric_version: str
    expected_live: float | None
    expected_ref: float | None


@dataclass(frozen=True)
class Execution:
    id: str
    decision_id: str
    status: str
    action_id: str
    action_version: int
    executed_at: int
    comparable: bool


@dataclass(frozen=True)
class Outcome:
    id: str
    execution_id: str
    metric_version: str
    revision: int
    measured_at: int
    y: float | None
    unit: str
    method: str
    permission: bool
    quality: float = 1.0
    q_meas: float | None = None
    q_comp: float | None = None
    q_exec: float | None = None


def effective_outcome_quality(outcome: Outcome) -> float:
    """Compute kappa_feedback = q_meas * q_comp * q_exec when decomposed factors are supplied (§7.9)."""
    factors = (outcome.q_meas, outcome.q_comp, outcome.q_exec)
    if all(v is not None for v in factors):
        for v in factors:
            if type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1:
                raise ValueError("invalid_outcome_metric")
        return max(0.0, min(1.0, float(outcome.q_meas) * float(outcome.q_comp) * float(outcome.q_exec)))
    if any(v is not None for v in factors):
        raise ValueError("incomplete_feedback_quality_factors")
    return float(outcome.quality)


def aggregate_repeated_measurements(values: tuple[float, ...], qualities: tuple[float, ...] | None = None) -> tuple[float, float]:
    """Aggregate repeated measurements within the same execution-outcome episode (§7.9)."""
    if not values or any(type(v) not in (int, float) or not isfinite(v) for v in values):
        raise ValueError("invalid_repeated_measurements")
    if qualities is None:
        return fsum(values) / len(values), 1.0
    if len(qualities) != len(values) or any(type(q) not in (int, float) or not isfinite(q) or not 0 <= q <= 1 for q in qualities):
        raise ValueError("invalid_measurement_qualities")
    total_q = fsum(qualities)
    if total_q <= 0:
        return fsum(values) / len(values), 0.0
    return fsum(v * q for v, q in zip(values, qualities)) / total_q, total_q / len(qualities)


@dataclass(frozen=True)
class ACER:
    decision: Decision
    execution: Execution
    observation: Outcome
    available_at: int
    seq: int
    deviation_live: float | None
    deviation_ref: float | None
    eligible: bool
    reason: str
    reference_eligible: bool = False


class OfflineLedger:
    """Single-writer reference for atomic idempotency, independent of SQL or live code."""

    def __init__(self):
        self._rows = {}
        self._request_keys = {}
        self._decision_lineage = {}
        self._last_seq = 0
        self._last_time = 0

    def a4_record(self, key: str, decision: Decision, execution: Execution, outcome: Outcome,
                  available_at: int, seq: int, profile: dict) -> ACER:
        natural_key = (decision.scope, execution.id, outcome.metric_version, outcome.revision)
        request_key = (decision.scope, key)
        previous = self._request_keys.get(request_key) or self._rows.get(natural_key)
        if previous is not None:
            if (previous.decision, previous.execution, previous.observation) != (decision, execution, outcome):
                raise ValueError("idempotency_conflict")
            self._request_keys[request_key] = previous
            return previous
        if not key or seq <= max(self._last_seq, decision.history_cutoff) or available_at < self._last_time:
            raise ValueError("invalid_commit_watermark")
        if execution.decision_id != decision.id or outcome.execution_id != execution.id:
            raise ValueError("invalid_lineage")
        lineage_key = (decision.scope, decision.id)
        registered = self._decision_lineage.get(lineage_key)
        if registered is not None and registered != (decision, execution):
            raise ValueError("immutable_decision_execution_lineage")
        if (decision.partition[:3] != (profile["profile_id"], decision.scope, profile["scope"]["crop"])
            or decision.metric_version != decision.partition[-1]):
            raise ValueError("invalid_scope_or_metric_lineage")
        if not any((action["id"], action["version"]) == decision.partition[3:5] for action in profile["actions"]):
            raise ValueError("unknown_action_version")
        if not decision.decided_at <= execution.executed_at <= outcome.measured_at <= available_at:
            raise ValueError("invalid_event_chronology")
        metric = profile["metric"]
        if (outcome.unit != metric["unit"] or outcome.metric_version != decision.metric_version
            or outcome.metric_version != profile["scope"]["metric"]
            or any(type(y) not in (int, float) or not isfinite(y) or not metric["lower"] <= y <= metric["upper"]
                   for y in (decision.expected_live, decision.expected_ref)
                   + ((outcome.y,) if outcome.y is not None else ()) if y is not None)
            or type(outcome.quality) not in (int, float) or not isfinite(outcome.quality)
            or not 0 <= outcome.quality <= 1):
            raise ValueError("invalid_outcome_metric")
        prior = self._rows.get((*natural_key[:-1], outcome.revision - 1))
        if outcome.revision < 1 or (outcome.revision > 1 and
                                    (prior is None or prior.decision != decision or prior.execution != execution)):
            raise ValueError("invalid_revision")
        if any(row.observation.id == outcome.id for row in self._rows.values()):
            raise ValueError("observation_identity_reused")
        elapsed = outcome.measured_at - execution.executed_at
        action_matches = (execution.action_id, execution.action_version) == decision.partition[3:5]
        if execution.status != "performed" or not execution.comparable or not action_matches:
            reason = "execution_not_comparable"
        elif outcome.y is None or not outcome.permission or outcome.method != metric.get("method", "blinded_sim_day7"):
            reason = "outcome_missing_or_unverified"
        elif not metric["min_followup_seconds"] <= elapsed <= metric["max_followup_seconds"]:
            reason = "outside_followup_window"
        else:
            reason = "eligible"
        outcome_quality = effective_outcome_quality(outcome)
        eligible = reason == "eligible" and outcome_quality > 0
        if reason == "eligible" and not eligible:
            reason = "outcome_quality_insufficient"
        # An independently comparable outcome does not need a reference prediction
        # to enter relationship history. Do not synthesize unavailable residuals.
        ref_eligible = eligible and decision.expected_ref is not None
        row = ACER(decision, execution, outcome, available_at, seq,
                   outcome.y - decision.expected_live if eligible and decision.expected_live is not None else None,
                   outcome.y - decision.expected_ref if ref_eligible else None, eligible, reason, ref_eligible)
        self._rows[natural_key] = row
        self._request_keys[request_key] = row
        self._decision_lineage[lineage_key] = (decision, execution)
        self._last_seq, self._last_time = seq, available_at
        return row

    def cases(self, scope: str) -> tuple[Case, ...]:
        # Keep invalidated revisions so as-of history cannot revive an older eligible result.
        return tuple(Case(row.execution.id, row.observation.revision, row.seq,
                          row.decision.group, row.decision.partition, row.decision.context,
                          row.observation.y if row.eligible else 0.0,
                          row.deviation_ref, row.eligible, effective_outcome_quality(row.observation))
                     for row in self._rows.values() if row.decision.scope == scope)


@dataclass(frozen=True)
class Association:
    rho: float | None
    groups: tuple[str, ...]
    coverage: float
    supported: bool
    neighbors: tuple[tuple[str, float], ...] = ()
    pairs: tuple[tuple[str, str, float, float, float], ...] = ()
    weight_mass: float = 0.0
    weight_concentration: float = 0.0


def a5_screen(anchor: Case, attribute: str, historical_audit: tuple[Case, ...],
              profile: dict, *, index: HistoricalContextIndex | None = None) -> Association:
    cfg, geometry = profile["cnda"], profile["geometry"]
    allowed_candidates = tuple(cfg.get("candidates") or cfg["pair"])
    if attribute not in allowed_candidates:
        raise ValueError("unregistered attribution")
    core = tuple(geometry["reference"])
    if (not anchor.eligible or anchor.residual_ref is None or not isfinite(anchor.residual_ref)
        or not set(core).issubset(dict(anchor.context))):
        return Association(None, (), 0, False)
    eligible_cases = tuple(
        case for case in visible_cases(historical_audit, anchor.seq - 1)
        if case.partition == anchor.partition and case.group != anchor.group
        and case.episode != anchor.episode and set(core).issubset(dict(case.context))
    )
    active_index = index if (
        index is not None and index.is_valid_for(core, {}, profile, "reference", anchor.seq - 1)
    ) else get_or_build_index(
        eligible_cases, core, {}, profile, "reference", metric_version=profile["scope"]["metric"], cutoff=anchor.seq - 1,
    )
    # Pin the common neighborhood before inspecting candidate feature availability.
    neighbors = active_index.query(anchor.context, geometry["radius"], geometry["k"])
    sigma = geometry.get("sigma_ref", geometry["sigma"])
    pairs = []
    for distance, _, _, case in neighbors:
        x = dict(case.context).get(attribute)
        if (type(x) in (int, float) and isfinite(x) and case.residual_ref is not None
                and isfinite(case.residual_ref) and 0 < case.quality <= 1):
            pairs.append((case.episode, case.group, exp(-distance / (2 * sigma ** 2)) * case.quality,
                          float(x), case.residual_ref))
    coverage = len(pairs) / len(neighbors) if neighbors else 0
    groups = tuple(sorted({group for _, group, _, _, _ in pairs}))
    totals = {group: fsum(w for _, g, w, _, _ in pairs if g == group) for group in groups}
    audited = tuple((episode, group, w * min(1, geometry["group_cap"] / totals[group]), x, y)
                    for episode, group, w, x, y in pairs)
    trace = tuple((case.episode, distance) for distance, _, _, case in neighbors)
    mass = fsum(w for _, _, w, _, _ in audited)
    concentration = mass**2 / fsum(w*w for _, _, w, _, _ in audited) if mass else 0.0
    details = (trace, audited, mass, concentration)
    if (len(pairs) < cfg.get("min_observations", cfg["min_groups"])
        or len(groups) < cfg["min_groups"] or coverage < cfg["min_coverage"]):
        return Association(None, groups, coverage, False, *details)
    pairs = [(group, w, x, y) for _, group, w, x, y in audited]

    def correlation(rows):
        mass = fsum(w for _, w, _, _ in rows)
        if mass < cfg["min_weight"]:
            return None
        xbar = fsum(w * x for _, w, x, _ in rows) / mass
        ybar = fsum(w * y for _, w, _, y in rows) / mass
        vx = fsum(w * (x - xbar)**2 for _, w, x, _ in rows) / mass
        vy = fsum(w * (y - ybar)**2 for _, w, _, y in rows) / mass
        if min(vx, vy) < cfg["min_variance"]:
            return None
        cov = fsum(w * (x - xbar) * (y - ybar) for _, w, x, y in rows) / mass
        return max(-1, min(1, cov / sqrt(vx * vy)))

    rho = correlation(pairs)
    if rho is None or abs(rho) < cfg["min_abs_rho"]:
        return Association(rho, groups, coverage, False, *details)
    stable = all((other := correlation([pair for pair in pairs if pair[0] != group])) is not None
                 and rho * other > 0 for group in groups)
    return Association(rho, groups, coverage, stable, *details)


def a5_screen_all(anchor: Case, historical_audit: tuple[Case, ...], erp: ERP,
                  profile: dict) -> tuple[dict[str, Association], str | None, str | None, int]:
    """Screen all registered candidate attributes with multiplicity tracking (§7.10.5)."""
    cfg = profile["cnda"]
    candidates = tuple(cfg.get("candidates") or cfg["pair"])
    results = {attr: a5_screen(anchor, attr, historical_audit, profile) for attr in candidates}
    weights = dict(erp.weights)
    lower = profile["transfer"]["lower"]
    upper = profile["transfer"]["upper"]
    supported = sorted(
        (attr for attr, assoc in results.items() if assoc.supported and weights.get(attr, 0.0) < upper - EPSILON),
        key=lambda attr: (-abs(results[attr].rho or 0.0), attr),
    )
    receiver = supported[0] if supported else None
    donor = None
    if receiver is not None:
        donors = sorted(
            (attr for attr in candidates if attr != receiver and weights.get(attr, 0.0) > lower + EPSILON),
            key=lambda attr: (abs(results[attr].rho or 0.0), -weights.get(attr, 0.0), attr),
        )
        donor = donors[0] if donors else None
    return results, receiver, donor, len(candidates)


@dataclass(frozen=True)
class Block:
    starts: int
    ends: int
    groups: frozenset[str]


def independent_blocks(*blocks: Block) -> bool:
    return (all(block.starts <= block.ends and block.groups for block in blocks)
            and all(a.ends < b.starts for a, b in zip(blocks, blocks[1:]))
            and sum(len(block.groups) for block in blocks) == len(set().union(*(block.groups for block in blocks))))


def paired_lower(differences: dict[str, float], lo: float, hi: float,
                 alpha: float, comparisons: int, min_groups: int) -> float | None:
    if (not 0 < alpha < 1 or comparisons < 1 or not lo < hi
        or any(not isfinite(x) or not lo - EPSILON <= x <= hi + EPSILON for x in differences.values())):
        raise ValueError("invalid_bounded_comparison")
    if len(differences) < min_groups:
        return None
    return fsum(differences.values()) / len(differences) - (hi - lo) * sqrt(
        log(comparisons / alpha) / (2 * len(differences))
    )


def information_gain(y: float, old: float, new: float, old_cost: float, new_cost: float, profile: dict) -> float:
    beta = profile["acquisition"]["cost_coefficient"]
    return (abs(y - old) - abs(y - new)) / 100 - beta * (new_cost - old_cost)


def policy_utility(y: float, action_cost: float, evidence_cost: float, risk: float, profile: dict) -> float:
    return (y / 100 - profile["decision"]["action_cost_coefficient"] * action_cost
            - profile["acquisition"]["cost_coefficient"] * evidence_cost
            - profile["decision"]["risk_coefficient"] * risk)


@dataclass(frozen=True)
class ERP:
    version: int
    weights: tuple[tuple[str, float], ...]
    included: frozenset[str]
    spent: float
    promotions: int


def a6_transfer(erp: ERP, receiver: str, donor: str, profile: dict) -> ERP:
    weights, cfg = dict(erp.weights), profile["transfer"]
    if (set(weights) != set(profile["optional"]) or len(weights) != len(erp.weights)
        or any(not isfinite(w) or not cfg["lower"] <= w <= cfg["upper"] for w in weights.values())
        or not isclose(fsum(weights.values()), 1, rel_tol=0, abs_tol=EPSILON)
        or not 0 <= erp.spent <= cfg["epoch_total_variation"] + EPSILON):
        raise ValueError("invalid_active_erp")
    allowed = set(profile["cnda"].get("candidates") or profile["cnda"]["pair"])
    if receiver == donor or not {receiver, donor}.issubset(allowed):
        raise ValueError("unregistered_transfer")
    if erp.promotions >= profile["cnda"]["max_promotions_per_epoch"]:
        return erp
    step = min(cfg["step"], cfg["upper"] - weights[receiver], weights[donor] - cfg["lower"],
               cfg["epoch_total_variation"] - erp.spent)
    if step <= EPSILON:
        return erp
    weights[receiver] += step
    weights[donor] -= step
    return ERP(erp.version + 1, tuple(sorted(weights.items())), a1_inclusion(weights, erp.included, profile),
               erp.spent + step, erp.promotions + 1)


def a6_promote(active: ERP, expected_parent: int, receiver: str, donor: str, candidate: ERP,
               association: Association, discovery: Block, confirmation: Block, promotion: Block,
               confirmation_gain: dict[str, float], utility_gain: dict[str, float], outcome_gain: dict[str, float],
               violations: int, profile: dict, *, coverage_delta: float | None = None,
               cost_delta: float | None = None,
               forecast_loss_delta: float | None = None) -> tuple[ERP, str]:
    cfg = profile["cnda"]
    if active.version != expected_parent:
        return active, "stale_parent"
    if not association.supported or not independent_blocks(discovery, confirmation, promotion):
        return active, "insufficient_independence"
    if (not set(association.groups).issubset(discovery.groups)
        or set(confirmation_gain) != confirmation.groups
        or set(utility_gain) != promotion.groups or set(outcome_gain) != promotion.groups):
        return active, "incomplete_or_unmatched_block"
    if candidate == active or a6_transfer(active, receiver, donor, profile) != candidate:
        return active, "no_tested_transfer"
    alpha = cfg["alpha_family"] / (2 * cfg["max_promotions_per_epoch"])
    evidence_span = 1 + profile["acquisition"]["cost_coefficient"]
    utility_span = (1 + profile["acquisition"]["cost_coefficient"] + profile["decision"]["action_cost_coefficient"]
                    + profile["decision"]["risk_coefficient"])
    confirmed = paired_lower(confirmation_gain, -evidence_span, evidence_span, alpha,
                             cfg["confirmation_comparisons"], cfg["min_groups"])
    value = paired_lower(utility_gain, -utility_span, utility_span, alpha, 2, cfg["min_groups"])
    outcome = paired_lower(outcome_gain, -1, 1, alpha, 2, cfg["min_groups"])
    if confirmed is None or confirmed <= cfg["information_gain_margin"]:
        return active, "information_value_unconfirmed"
    if (("promotion_min_coverage_delta" in cfg and (
           coverage_delta is None or not isfinite(coverage_delta) or not -1 <= coverage_delta <= 1
           or coverage_delta < cfg["promotion_min_coverage_delta"]))
        or ("promotion_max_cost_delta" in cfg and (
           cost_delta is None or not isfinite(cost_delta) or not -1 <= cost_delta <= 1
           or cost_delta > cfg["promotion_max_cost_delta"]))):
        return active, "coverage_or_resource_gate_failed"
    if "promotion_max_forecast_loss_delta" in cfg and (
        forecast_loss_delta is None or not isfinite(forecast_loss_delta)
        or not -1 <= forecast_loss_delta <= cfg["promotion_max_forecast_loss_delta"]
    ):
        return active, "forecast_loss_gate_failed"
    if (violations != 0 or value is None or value <= cfg["policy_gain_margin"]
        or outcome is None or outcome < -cfg["outcome_noninferiority_margin"]):
        return active, "promotion_gates_failed"
    return candidate, "promoted_offline"


class PromotionEpoch:
    """Reserve the test family even when a candidate is rejected."""

    def __init__(self):
        self._attempts = {}

    def evaluate(self, attempt_id: str, **inputs) -> tuple[ERP, str]:
        profile = inputs["profile"]
        # Serialize the immutable parts and copy input maps before saving an attempted result.
        payload = {key: dict(value) if isinstance(value, dict) else value for key, value in inputs.items()
                   if key != "profile"}
        payload["profile"] = dumps(profile, sort_keys=True)
        previous = self._attempts.get(attempt_id)
        if previous is not None:
            if previous[0] != payload:
                raise ValueError("promotion_attempt_conflict")
            return previous[1]
        if len(self._attempts) >= profile["cnda"]["max_promotions_per_epoch"]:
            return inputs["active"], "attempt_budget_exhausted"
        result = a6_promote(**inputs)
        self._attempts[attempt_id] = (payload, result)
        return result


def a0_to_a3(initial: tuple[Evidence, ...], deliveries: tuple[RecordedDelivery, ...],
             scope: EvidenceContext, cohort: str, history: tuple[Case, ...], history_cutoff: int,
             priors: dict[Partition, float], erp: ERP, initial_cost: float, profile: dict):
    trace = a1_replay(initial, deliveries, scope, erp, initial_cost, profile)
    facts = dict(trace.selected_facts)
    query = a2_context(facts, trace.readiness, profile)
    estimates = {}
    if query:
        for action in profile["actions"]:
            partition = (profile["profile_id"], cohort, profile["scope"]["crop"], action["id"],
                         action["version"], profile["scope"]["metric"])
            estimates[action["id"]] = a3_estimate(
                query, history, history_cutoff, partition, dict(erp.weights), priors.get(partition), profile
            )
    selected, reasons = a3_rank(trace.readiness, facts, estimates, profile)
    return trace, query, selected, estimates, reasons


def select_audit_attributes(decision_id: str, erp: ERP, profile: dict, *, sample_rate: float = 0.25) -> tuple[str, ...]:
    """Deterministically select optional attributes for independent audit collection (§7.10.6, Claim 19).

    Attributes currently suppressed below the inclusion floor are prioritized for audit sampling
    independently of the active operational decision snapshot.
    """
    if not 0 <= sample_rate <= 1:
        raise ValueError("invalid_audit_sample_rate")
    suppressed = tuple(sorted(set(profile["optional"]) - erp.included))
    pool = suppressed if suppressed else tuple(sorted(profile["optional"]))
    if not pool or sample_rate <= 0:
        return ()
    digest = sha256(f"{decision_id}:{erp.version}".encode()).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket > sample_rate:
        return ()
    return pool


def a6_rollback_erp(active: ERP, target_erp: ERP, profile: dict) -> ERP:
    """Create a new monotonic ERP version restoring a prior validated weight configuration (§7.3.2, §7.18)."""
    weights = dict(target_erp.weights)
    cfg = profile["transfer"]
    if (set(weights) != set(profile["optional"])
        or any(not isfinite(w) or not cfg["lower"] <= w <= cfg["upper"] for w in weights.values())
        or not isclose(fsum(weights.values()), 1, rel_tol=0, abs_tol=EPSILON)):
        raise ValueError("invalid_rollback_target")
    return ERP(
        active.version + 1,
        tuple(sorted(weights.items())),
        a1_inclusion(weights, active.included, profile),
        active.spent,
        active.promotions,
    )


def evaluate_deterioration(parent_mae: float, current_mae: float, parent_utility: float,
                           current_utility: float, *, max_mae_increase: float = 3.0,
                           max_utility_drop: float = 0.03) -> tuple[bool, str]:
    """Detect post-promotion performance deterioration for rollback or suspension (§7.12.3)."""
    if not all(isfinite(v) for v in (parent_mae, current_mae, parent_utility, current_utility)):
        return False, "insufficient_monitoring_metrics"
    mae_delta = current_mae - parent_mae
    utility_delta = current_utility - parent_utility
    if mae_delta > max_mae_increase or utility_delta < -max_utility_drop:
        return True, "deterioration_detected_rollback_recommended"
    return False, "within_noninferiority_bounds"
