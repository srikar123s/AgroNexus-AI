"""Isolated orchestration for the A0–A6 executable research workflow."""
from dataclasses import asdict
from math import isfinite
from hashlib import sha256
import json
from uuid import uuid4

from .algorithm_profile import load_profile, ref
from .store import active, activate, get, put, records, watermark


def plain(x):
    if hasattr(x, "__dataclass_fields__"):
        return plain(asdict(x))
    if isinstance(x, dict):
        return {key: plain(val) for key, val in x.items()}
    if isinstance(x, (set, frozenset)):
        return [plain(v) for v in sorted(x)]
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    return x


def profile():
    p = load_profile()
    if p["scope"]["environment"] != "simulation":
        raise ValueError("Only the isolated synthetic profile is enabled")
    return p


def fingerprint(p):
    return sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def convert_context(pairs):
    return tuple(tuple(x) for x in pairs)


def decision_obj(d):
    return ref.Decision(**{**d, "partition": tuple(d["partition"]), "context": convert_context(d["context"])})


def erp_obj(obj):
    p = obj["payload"]
    return ref.ERP(obj["version"], convert_context(p["weights"]), frozenset(p["included"]), p["spent"], p["promotions"])


def current_erp(cx, scope, p):
    found = active(cx, scope, p["profile_id"])
    if found is None:
        weights = {k: v["weight"] for k, v in p["optional"].items()}
        found = activate(cx, scope, p["profile_id"], None, {
            "weights": sorted(weights.items()), "included": sorted(ref.a1_inclusion(weights, frozenset(), p)),
            "spent": 0, "promotions": 0, "profile_sha256": fingerprint(p),
        })
    if found["payload"].get("profile_sha256") != fingerprint(p):
        raise ValueError("profile configuration changed; use a new profile identifier or scope")
    return erp_obj(found)


def require(cx, scope, kind, ident):
    result = get(cx, scope, kind, ident)
    if result is None:
        raise LookupError(f"Unknown {kind} in this scope")
    return result


def idempotent(cx, scope, kind, key, body):
    old = get(cx, scope, "request", f"{kind}:{key}")
    if not old:
        return None
    if old["payload"]["input"] != body:
        raise ValueError("idempotency_conflict")
    return old["payload"]["result"]


def remember(cx, scope, kind, key, body, result):
    put(cx, scope, "request", f"{kind}:{key}", {"input": body, "result": result})
    return result


def replay_ledger(cx, scope, p):
    engine = ref.OfflineLedger()
    for row in records(cx, scope, "acer"):
        d = row["payload"]
        engine.a4_record(d["key"], decision_obj(d["decision"]), ref.Execution(**d["execution"]),
                         ref.Outcome(**d["observation"]), d["available_at"], row["seq"], p)
    return engine


def partition(p, scope, action):
    return (p["profile_id"], scope, p["scope"]["crop"], action["id"], action["version"], p["scope"]["metric"])


def seed_development(store, scope, key, body):
    """Freeze compatible development-only synthetic rows; never reuse as acquired/audit evidence."""
    p = profile()
    with store.write() as cx:
        old = idempotent(cx, scope, "development", key, body)
        if old is not None:
            return old
        if records(cx, scope, "decision") or records(cx, scope, "development"):
            raise ValueError("development set is frozen; use a new research scope")
        groups = set()
        for item in body["cases"]:
            action = next((a for a in p["actions"] if a["id"] == item["action"]), None)
            if action is None or not isfinite(item["outcome"]) or not 0 <= item["outcome"] <= 100:
                raise ValueError("invalid development row")
            if not item["group"].startswith("dev-"):
                raise ValueError("development groups must start with dev-")
            validate_context(item["context"], p)
            groups.add(item["group"])
            put(cx, scope, "development", item["id"], item)
        result = {"cases": len(body["cases"]), "groups": len(groups), "synthetic": True}
        return remember(cx, scope, "development", key, body, result)


def validate_context(ctx, p):
    if not set(p["geometry"]["reference"]).issubset(ctx) or not set(ctx).issubset(p["geometry"]["base_weights"]):
        raise ValueError("incomplete or unknown context")
    for k, v in ctx.items():
        if k == "stage":
            if v not in ref.STAGES:
                raise ValueError("invalid crop stage")
        elif type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1:
            raise ValueError("context numerics must be normalized")


def decision(store, scope, key, body):
    p = profile()
    with store.write() as cx:
        old = idempotent(cx, scope, "decision", key, body)
        if old is not None:
            return old
        if body["group"].startswith("dev-"):
            raise ValueError("development group cannot be reused")
        if body["decided_at"] < body["evidence_cutoff"] or body["target_at"] < body["evidence_cutoff"]:
            raise ValueError("invalid decision or target chronology")
        erp = current_erp(cx, scope, p)
        cutoff = watermark(cx, scope)
        available = {r["seq"] for r in records(cx, scope, "acer", cutoff)
                     if r["payload"]["available_at"] <= body["evidence_cutoff"]}
        timeline = tuple(case for case in replay_ledger(cx, scope, p).cases(scope) if case.seq in available)
        seed = []
        for row in records(cx, scope, "development", cutoff):
            item = row["payload"]
            action = next(a for a in p["actions"] if a["id"] == item["action"])
            seed.append(ref.Case("seed:" + item["id"], 1, row["seq"], item["group"],
                                  partition(p, scope, action), tuple(sorted(item["context"].items())), item["outcome"], 0))
        priors = {pt: prior for a in p["actions"] if
                  (prior := ref.a3_prior(tuple(seed), cutoff, (pt := partition(p, scope, a)), p)) is not None}
        if p["geometry"].get("illustrative_prior") is not None:
            for a in p["actions"]:
                priors.setdefault(partition(p, scope, a), p["geometry"]["illustrative_prior"])
        history = tuple(seed) + timeline
        ident = uuid4().hex
        package = put(cx, scope, "evidence_manifest", ident, {
            "initial": body["evidence"], "deliveries": body["deliveries"], "audit": body["audit_evidence"],
            "cutoff": body["evidence_cutoff"], "history_cutoff": cutoff,
        })
        evidence_scope = ref.EvidenceContext(
            body["field"], body["zone"], body["evidence_cutoff"], package["seq"], body["target_at"],
            latitude=body.get("latitude"), longitude=body.get("longitude"),
        )
        def evidence(item):
            return ref.Evidence(**item, available_seq=package["seq"])
        initial = tuple(evidence(x) for x in body["evidence"])
        deliveries = tuple(ref.RecordedDelivery(
            ref.Offer(d["id"], tuple(sorted(d["gains"].items())), d["cost"], d["seconds"],
                      bytes_estimate=d.get("bytes_estimate", 0), cached=d.get("cached", False), failed=d.get("failed", False)),
            tuple(evidence(x) for x in d["evidence"]),
        ) for d in body["deliveries"])
        audit = tuple(evidence(x) for x in body["audit_evidence"])
        all_ids = [x.id for x in (*initial, *audit, *(i for d in deliveries for i in d.evidence))]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("evidence identities must be unique within a decision")
        trace, context, chosen, estimates, rejected = ref.a0_to_a3(
            initial, deliveries, evidence_scope, scope, history, cutoff, priors, erp, body["initial_cost"], p)
        audit_sample = ref.select_audit_attributes(ident, erp, p, sample_rate=body.get("audit_sample_rate", 0.25))
        audit_facts = ref.a0_resolve(audit, evidence_scope, p)
        # Audit-only evidence never enters A0–A3 operational estimates.
        audit_context = {k: v.value for k, v in audit_facts.items()
                         if k in p["optional"] and v.score >= p["optional"][k]["min_context_score"]}
        typed = None
        if chosen:
            action = next(a for a in p["actions"] if a["id"] == chosen)
            pt = partition(p, scope, action)
            core = tuple((name, dict(context)[name]) for name in p["geometry"]["reference"])
            baseline = ref.a3_estimate(core, history, cutoff, pt, {}, priors.get(pt), p, mode="reference")
            if estimates[chosen].mean is not None:
                typed = plain(ref.Decision(ident, pt, scope, body["group"], context, cutoff, body["decided_at"],
                                           erp.version, p["scope"]["metric"], estimates[chosen].mean, baseline.mean))
        consulted = set(x[0] for x in trace.calls)
        grades = plain([(x.id, ref.a0_grade(x, evidence_scope, p)) for x in
                        (*initial, *(i for d in deliveries if d.offer.id in consulted for i in d.evidence))])
        idx_id = f"idx-v{erp.version}-c{cutoff}"
        if get(cx, scope, "index_snapshot", idx_id) is None:
            weights_digest = sha256(json.dumps(dict(erp.weights), sort_keys=True).encode()).hexdigest()[:16]
            put(cx, scope, "index_snapshot", idx_id, {
                "erp_version": erp.version,
                "metric_version": p["scope"]["metric"],
                "cutoff": cutoff,
                "case_count": len(history),
                "backend": "sklearn_balltree" if ref.HAS_BALLTREE else "exact_linear",
                "weights_digest": weights_digest,
            })
        snapshot = {"id": ident, "status": "recommendation" if typed else "defer",
                    "reason": None if typed else ("no_reference_prediction" if chosen else "no_supported_candidate"),
                    "action": chosen if typed else None, "decision": typed, "history_cutoff": cutoff,
                    "erp": plain(erp), "trace": plain(trace), "estimates": plain(estimates), "rejected": rejected,
                    "candidate_scores": {a["id"]: plain(ref.a3_candidate_score(a, estimates[a["id"]], p))
                                         for a in p["actions"] if a["id"] in estimates and estimates[a["id"]].mean is not None},
                    "audit_facts": plain(audit_facts), "audit_context": audit_context,
                    "audit_sampled_attributes": list(audit_sample),
                    "audit_resource_accounting": {
                        "audit_items": len(audit),
                        "audit_bytes": sum(x.payload_bytes for x in audit),
                        "sampled_attributes": list(audit_sample),
                    },
                    "index_snapshot_id": idx_id,
                    "index_backend": "sklearn_balltree" if ref.HAS_BALLTREE else "exact_linear",
                    "request": body, "grades": grades,
                    "profile": p["profile_id"], "profile_sha256": fingerprint(p),
                    "synthetic": True}
        put(cx, scope, "decision", ident, snapshot, links=(("evidence_manifest", ident),))
        return remember(cx, scope, "decision", key, body, snapshot)


def execution(store, scope, key, body):
    p = profile()
    with store.write() as cx:
        old = idempotent(cx, scope, "execution", key, body)
        if old is not None:
            return old
        d = require(cx, scope, "decision", body["decision_id"])["payload"]["decision"]
        if d is None:
            raise ValueError("a deferred decision has no execution")
        if body["executed_at"] < d["decided_at"]:
            raise ValueError("execution precedes decision")
        if not any(a["id"] == body["action_id"] and a["version"] == body["action_version"] for a in p["actions"]):
            raise ValueError("unknown actual action version")
        if get(cx, scope, "execution_by_decision", body["decision_id"]):
            raise ValueError("execution already recorded for decision")
        ident = uuid4().hex
        e = plain(ref.Execution(id=ident, **body))
        put(cx, scope, "execution", ident, e, links=(("decision", body["decision_id"]),))
        put(cx, scope, "execution_by_decision", body["decision_id"], {"execution": ident},
            links=(("execution", ident),))
        return remember(cx, scope, "execution", key, body, e)


def outcome(store, scope, key, body):
    p = profile()
    with store.write() as cx:
        old = idempotent(cx, scope, "outcome", key, body)
        if old is not None:
            return old
        current_erp(cx, scope, p)
        e = ref.Execution(**require(cx, scope, "execution", body["execution_id"])["payload"])
        d = decision_obj(require(cx, scope, "decision", e.decision_id)["payload"]["decision"])
        o = ref.Outcome(**{k: v for k, v in body.items() if k != "available_at"})
        natural = f"{e.id}:{o.metric_version}:{o.revision}"
        existing = get(cx, scope, "acer", natural)
        if existing:
            row = existing["payload"]
            if row["observation"] != plain(o) or row["available_at"] != body["available_at"]:
                raise ValueError("immutable observation revision conflict")
            return remember(cx, scope, "outcome", key, body, row)
        ledger = replay_ledger(cx, scope, p)
        put(cx, scope, "observation", o.id, plain(o), links=(("execution", e.id),))
        predicted_seq = watermark(cx, scope) + 1
        row = plain(ledger.a4_record(key, d, e, o, body["available_at"], predicted_seq, p))
        row["key"] = key
        row["relationship_admission"] = row["eligible"]
        row["erp_status"] = "held_pending_independent_confirmation"
        rec = put(cx, scope, "acer", natural, row, links=(("observation", o.id), ("execution", e.id)))
        if rec["seq"] != predicted_seq:
            raise RuntimeError("unexpected change to event sequence")
        return remember(cx, scope, "outcome", key, body, row)


def as_case(row):
    d = row["payload"]
    decision = decision_obj(d["decision"])
    obs = d["observation"]
    return ref.Case(d["execution"]["id"], obs["revision"], row["seq"], decision.group,
                    decision.partition, decision.context, obs["y"] if d["eligible"] else 0,
                    d["deviation_ref"], d["eligible"], obs.get("quality", 1.0))


def attribution(store, scope, key, body):
    p = profile()
    with store.write() as cx:
        old = idempotent(cx, scope, "attribution", key, body)
        if old is not None:
            return old
        anchor_record = require(cx, scope, "acer", body["anchor"])
        anchor = as_case(anchor_record)
        start, end = body["discovery_start"], body["discovery_end"]
        if not anchor.eligible or anchor_record["payload"]["deviation_ref"] is None:
            raise ValueError("anchor needs a confirmed execution and reference deviation")
        if not start <= end < anchor_record["payload"]["available_at"]:
            raise ValueError("discovery must predate anchor availability")
        historical, discovery_links = [], []
        # Preserve the latest revision as-of the anchor, even when it invalidates an earlier result.
        latest = {}
        for row in records(cx, scope, "acer", anchor.seq - 1):
            latest[row["payload"]["execution"]["id"]] = row
        for row in latest.values():
            d = row["payload"]
            if not start <= d["available_at"] <= end or d["deviation_ref"] is None or not d["eligible"]:
                continue
            case = as_case(row)
            frozen = require(cx, scope, "decision", d["decision"]["id"])["payload"]
            # Use only the independently recorded audit channels, never substitute operationally selected channels.
            fixed = {k: v for k, v in case.context if k in p["geometry"]["reference"]}
            historical.append(ref.Case(case.episode, case.revision, case.seq, case.group, case.partition,
                                        tuple(sorted({**fixed, **frozen["audit_context"]}.items())), case.y,
                                        case.residual_ref, case.eligible, case.quality))
            if case.partition == anchor.partition and case.group != anchor.group:
                discovery_links.append(("acer", row["id"]))
        results = {attr: ref.a5_screen(anchor, attr, tuple(historical), p) for attr in p["cnda"]["pair"]}
        winners = sorted((k for k, a in results.items() if a.supported), key=lambda k: (-abs(results[k].rho), k))
        result = {"id": uuid4().hex, "anchor": body["anchor"], "anchor_group": anchor.group,
                  "anchor_available_at": anchor_record["payload"]["available_at"],
                  "parent_version": current_erp(cx, scope, p).version, "discovery_start": start,
                  "discovery_end": end, "groups": sorted({c.group for c in historical}),
                  "associations": plain(results), "receiver": winners[0] if winners else None,
                  "donor": next((k for k in results if winners and k != winners[0]), None),
                  "status": "screened_requires_independent_confirmation" if winners else "insufficient_association"}
        put(cx, scope, "attribution", result["id"], result, links=(("acer", body["anchor"]), *discovery_links))
        return remember(cx, scope, "attribution", key, body, result)


def _block(items, forbidden):
    groups = {x["group"] for x in items}
    if not items or forbidden.intersection(groups) or len(groups) != len(items):
        raise ValueError("each independent block needs distinct, nonoverlapping groups")
    return ref.Block(min(x["time"] for x in items), max(x["time"] for x in items), frozenset(groups))


def promotion(store, scope, key, body):
    p = profile()
    with store.write() as cx:
        old = idempotent(cx, scope, "promotion", key, body)
        if old is not None:
            return old
        screened = require(cx, scope, "attribution", body["attribution"])["payload"]
        erp = current_erp(cx, scope, p)
        if screened["parent_version"] != erp.version:
            raise ValueError("stale_parent")
        receiver, donor = screened["receiver"], screened["donor"]
        if receiver is None:
            raise ValueError("attribution is not supported")
        candidate = ref.a6_transfer(erp, receiver, donor, p)
        if plain(candidate) != body["tested_candidate"]:
            raise ValueError("promotion evidence is not for the exact proposed ERP")
        if len(records(cx, scope, "promotion")) >= p["cnda"]["max_promotions_per_epoch"]:
            raise ValueError("attempt budget exhausted for this isolated evaluation epoch")
        discovery = ref.Block(screened["discovery_start"], screened["discovery_end"], frozenset(screened["groups"]))
        excluded = {screened["anchor_group"], *(r["payload"]["group"] for r in records(cx, scope, "development"))}
        confirms = _block(body["confirmation"], excluded)
        promotes = _block(body["promotion"], excluded)
        if confirms.starts <= screened["anchor_available_at"]:
            raise ValueError("confirmation must be after anchor availability")
        if not ref.independent_blocks(discovery, confirms, promotes):
            raise ValueError("validation blocks overlap by group or chronology")
        assoc_d = screened["associations"][receiver]
        association = ref.Association(**{**assoc_d, "groups": tuple(assoc_d["groups"])})
        known_actions = {(a["id"], a["version"]) for a in p["actions"]}
        for row in body["confirmation"]:
            if (row["action_id"], row["action_version"]) not in known_actions:
                raise ValueError("confirmation must compare forecasts for a single known intervention version")
        for pair in body["promotion"]:
            for side in ("parent", "candidate"):
                if pair[side]["available"] != (pair[side]["prediction"] is not None):
                    raise ValueError("prediction and coverage flags disagree")
        confirmation_gain = {x["group"]: ref.information_gain(x["outcome"], x["parent_prediction"],
                             x["candidate_prediction"], x["parent_cost"], x["candidate_cost"], p)
                             for x in body["confirmation"]}
        utility_gain = {}
        outcome_gain = {}
        for x in body["promotion"]:
            def utility(row):
                return ref.policy_utility(row["outcome"], row["action_cost"], row["evidence_cost"], row["risk"], p)
            utility_gain[x["group"]] = utility(x["candidate"]) - utility(x["parent"])
            outcome_gain[x["group"]] = (x["candidate"]["outcome"] - x["parent"]["outcome"]) / 100
        coverage_delta = sum(int(x["candidate"]["available"]) - int(x["parent"]["available"])
                             for x in body["promotion"]) / len(body["promotion"])
        cost_delta = sum(x["candidate"]["evidence_cost"] - x["parent"]["evidence_cost"]
                         for x in body["promotion"]) / len(body["promotion"])
        prediction_pairs = [x for x in body["promotion"] if x["parent"]["available"] and x["candidate"]["available"]
                            and x["parent"]["prediction"] is not None and x["candidate"]["prediction"] is not None]
        forecast_loss_delta = (sum(abs(x["candidate"]["outcome"]-x["candidate"]["prediction"]) -
                                   abs(x["parent"]["outcome"]-x["parent"]["prediction"])
                                   for x in prediction_pairs) / (100 * len(prediction_pairs))) if prediction_pairs else None
        proposed, status = ref.a6_promote(
            erp, erp.version, receiver, donor, candidate, association, discovery, confirms, promotes,
            confirmation_gain, utility_gain, outcome_gain, sum(x["candidate"]["hard_violations"] for x in body["promotion"]),
            p, coverage_delta=coverage_delta, cost_delta=cost_delta, forecast_loss_delta=forecast_loss_delta,
        )
        result = {"id": uuid4().hex, "status": status, "before": plain(erp), "after": plain(proposed),
                  "attribution": screened["id"], "confirmation_gain": confirmation_gain,
                  "utility_gain": utility_gain, "outcome_gain": outcome_gain, "coverage_delta": coverage_delta,
                  "cost_delta": cost_delta, "forecast_loss_delta": forecast_loss_delta, "input": body, "synthetic": True}
        if proposed != erp:
            successor = {k: v for k, v in plain(proposed).items() if k != "version"}
            successor["promotion_id"] = result["id"]
            successor["profile_sha256"] = fingerprint(p)
            activated = activate(cx, scope, p["profile_id"], erp.version, successor)
            if activated["version"] != proposed.version:
                raise RuntimeError("ERP successor version mismatch")
        put(cx, scope, "promotion", result["id"], result, links=(("attribution", screened["id"]),))
        return remember(cx, scope, "promotion", key, body, result)


def candidate_erp(store, scope, attribution_id):
    p = profile()
    with store.read() as cx:
        a = require(cx, scope, "attribution", attribution_id)["payload"]
        live = active(cx, scope, p["profile_id"])
        if live is None or live["version"] != a["parent_version"]:
            raise ValueError("stale_parent")
        if not a["receiver"]:
            raise ValueError("attribution is not supported")
        return plain(ref.a6_transfer(erp_obj(live), a["receiver"], a["donor"], p))


def rollback_erp(store, scope, key, body):
    """Restore weights from an earlier immutable ERP version as a new monotonic version (§7.3.2, §7.18)."""
    from .store import versions as profile_versions
    p = profile()
    with store.write() as cx:
        old = idempotent(cx, scope, "rollback", key, body)
        if old is not None:
            return old
        erp = current_erp(cx, scope, p)
        if erp.version != body["expected_parent"]:
            raise ValueError("stale_parent")
        all_versions = profile_versions(cx, scope, p["profile_id"])
        target = next((v for v in all_versions if v["version"] == body["target_version"]), None)
        if target is None:
            raise LookupError("Unknown target ERP version")
        if target["version"] >= erp.version:
            raise ValueError("rollback target must precede active version")
        restored = ref.a6_rollback_erp(erp, erp_obj(target), p)
        successor = {k: v for k, v in plain(restored).items() if k != "version"}
        successor["rollback_from_version"] = erp.version
        successor["restored_from_version"] = target["version"]
        successor["rollback_reason"] = body["reason"]
        successor["profile_sha256"] = fingerprint(p)
        activated = activate(cx, scope, p["profile_id"], erp.version, successor)
        result = {
            "id": uuid4().hex, "status": "rolled_back",
            "before": plain(erp), "after": plain(restored),
            "restored_from_version": target["version"], "reason": body["reason"],
            "activated_version": activated["version"],
        }
        put(cx, scope, "rollback", result["id"], result)
        return remember(cx, scope, "rollback", key, body, result)
