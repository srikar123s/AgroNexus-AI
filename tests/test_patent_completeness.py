"""Tests for the completed A0–A6 mechanisms: BallTree index parity, Haversine, feedback decomposition,
multi-attribute CNDA, audit sampling, incremental R update, and monotonic ERP rollback.
"""
from __future__ import annotations

import json
import unittest
from fastapi.testclient import TestClient

from backend.patent_v3.algorithm_profile import load_profile, ref
from backend.patent_v3.api import make_app


class PatentCompletenessTest(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile()
        w = {k: v["weight"] for k, v in self.profile["optional"].items()}
        self.erp = ref.ERP(1, tuple(sorted(w.items())), frozenset(w), 0.0, 0)
        self.partition = (
            self.profile["profile_id"], "cohort", "tomato", "observe", 1, self.profile["scope"]["metric"],
        )

    def test_balltree_index_matches_exact_distance_and_rebuilds_on_weight_change(self):
        cases = tuple(
            ref.Case(
                episode=f"ep-{i}",
                revision=1,
                seq=i + 1,
                group=f"g-{i % 6}",
                partition=self.partition,
                context=(
                    ("stage", ("vegetative", "flowering", "fruiting")[i % 3]),
                    ("severity", round(0.1 + 0.03 * (i % 10), 3)),
                    ("rain", round(0.05 + 0.04 * (i % 12), 3)),
                    ("humidity", round(0.4 + 0.03 * (i % 10), 3)),
                    ("soil_moisture", round(0.2 + 0.05 * (i % 8), 3)),
                ),
                y=55.0 + (i % 15),
                residual_ref=float((i % 7) - 3),
                eligible=True,
                quality=1.0,
            )
            for i in range(25)
        )
        query = (
            ("stage", "flowering"),
            ("severity", 0.25),
            ("rain", 0.20),
            ("humidity", 0.55),
            ("soil_moisture", 0.45),
        )
        mask = ("stage", "severity", "rain", "humidity", "soil_moisture")
        w1 = {"rain": 0.30, "humidity": 0.50, "soil_moisture": 0.20}
        w2 = {"rain": 0.60, "humidity": 0.20, "soil_moisture": 0.20}

        idx = ref.HistoricalContextIndex(cases, mask, w1, self.profile, "adie", cutoff=25)
        self.assertTrue(idx.is_valid_for(mask, w1, self.profile, "adie", 25))
        self.assertFalse(idx.is_valid_for(mask, w2, self.profile, "adie", 25))

        indexed_hits = idx.query(query, self.profile["geometry"]["radius"], self.profile["geometry"]["k"])
        linear_hits = sorted(
            (
                (ref.a2_distance2(query, c.context, mask, w1, self.profile, "adie"), c.seq, c.episode, c)
                for c in cases
            ),
            key=lambda r: r[:3],
        )
        linear_hits = [r for r in linear_hits if r[0] <= self.profile["geometry"]["radius"] ** 2][:self.profile["geometry"]["k"]]
        self.assertEqual([r[2] for r in indexed_hits], [r[2] for r in linear_hits])
        for a, b in zip(indexed_hits, linear_hits):
            self.assertAlmostEqual(a[0], b[0], places=11)

        cached_same = ref.get_or_build_index(cases, mask, w1, self.profile, "adie", cutoff=25)
        cached_again = ref.get_or_build_index(cases, mask, w1, self.profile, "adie", cutoff=25)
        rebuilt_new_weights = ref.get_or_build_index(cases, mask, w2, self.profile, "adie", cutoff=25)
        self.assertIs(cached_same, cached_again)
        self.assertIsNot(cached_same, rebuilt_new_weights)

    def test_haversine_model_confidence_and_continuous_bounds_scaling(self):
        ctx = ref.EvidenceContext("f1", "z1", 1000, 5, 1000, latitude=11.60, longitude=76.08)
        ev = ref.Evidence(
            id="rain-geo", attribute="rain", value=25.0, unit="percent", source="sim_weather",
            source_version="1", tier="checked", scope="z1", observed_at=1000, available_at=1000,
            available_seq=5, forecast_from=1000, forecast_until=1500,
            latitude=11.60, longitude=76.08, model_confidence=0.80,
        )
        fact = ref.a0_grade(ev, ctx, self.profile)
        self.assertEqual(fact.reason, "accepted")
        self.assertAlmostEqual(fact.score, 0.80 * 0.90)
        self.assertAlmostEqual(ref.scale_continuous(25.0, 10.0, 40.0), 0.5)

    def test_feedback_quality_decomposition_and_incremental_r_identity(self):
        d = ref.Decision("d1", self.partition, "cohort", "g1", (("stage", "flowering"), ("severity", 0.3)),
                         0, 1000, 1, self.profile["scope"]["metric"], 60.0, 60.0)
        e = ref.Execution("e1", "d1", "performed", "observe", 1, 1001, True)
        m = 1001 + 7 * 86400
        out = ref.Outcome("o1", "e1", self.profile["scope"]["metric"], 1, m, 75.0, "percent",
                          "blinded_sim_day7", True, quality=1.0, q_meas=0.9, q_comp=0.8, q_exec=1.0)
        ledger = ref.OfflineLedger()
        acer = ledger.a4_record("k1", d, e, out, m, 1, self.profile)
        self.assertTrue(acer.eligible)
        self.assertAlmostEqual(ref.effective_outcome_quality(out), 0.72)

        avg, q_avg = ref.aggregate_repeated_measurements((70.0, 80.0), (0.5, 1.0))
        self.assertGreater(avg, 75.0)
        self.assertAlmostEqual(q_avg, 0.75)

        mu = (2.0 * 60.0 + 1.0 * 80.0 + 0.5 * 40.0) / (2.0 + 1.5)
        mu_next = ref.r_incremental_update(mu, 1.5, 0.8, 72.0, 2.0)
        self.assertAlmostEqual(mu_next, (220.0 + 0.8 * 72.0) / (3.5 + 0.8), places=10)

    def test_multi_attribute_cnda_audit_sampling_and_rollback(self):
        p = json.loads(json.dumps(self.profile))
        p["cnda"]["candidates"] = ["rain", "humidity", "soil_moisture"]
        core = (("stage", "flowering"), ("severity", 0.3))
        anchor = ref.Case("anchor", 1, 30, "anchor-g", self.partition, core, 60.0, 0.0)
        rows = tuple(
            ref.Case(
                f"ep-{i}", 1, i + 1, f"g-{i % 6}", self.partition,
                core + (("rain", 0.5), ("humidity", 0.5), ("soil_moisture", i / 25.0)),
                60.0, float(i),
            )
            for i in range(25)
        )
        results, receiver, donor, tested_count = ref.a5_screen_all(anchor, rows, self.erp, p)
        self.assertEqual(tested_count, 3)
        self.assertEqual(receiver, "soil_moisture")
        self.assertIn(donor, ("rain", "humidity"))
        self.assertTrue(results["soil_moisture"].supported)

        erp_with_suppressed = ref.ERP(1, (("humidity", 0.65), ("rain", 0.30), ("soil_moisture", 0.05)),
                                      frozenset({"humidity", "rain"}), 0.0, 0)
        sampled = ref.select_audit_attributes("dec-xyz", erp_with_suppressed, p, sample_rate=1.0)
        self.assertEqual(sampled, ("soil_moisture",))

        deteriorated, msg = ref.evaluate_deterioration(3.0, 7.5, 0.65, 0.58)
        self.assertTrue(deteriorated)
        self.assertEqual(msg, "deterioration_detected_rollback_recommended")

    def test_rollback_endpoint_preserves_monotonic_versions(self):
        token = "agronexus-local-test-operator-000"
        with TestClient(make_app(":memory:", token)) as client:
            auth = {"Authorization": f"Bearer {token}"}
            scope = "/patent/v3/rbtest"
            for i in range(1, 23):
                t = 1_762_000_000 + i * 700_000
                dec = client.post(f"{scope}/decisions", json={
                    "field": "field1", "zone": "zone1", "group": f"g-{i}",
                    "decided_at": t, "evidence_cutoff": t, "target_at": t,
                    "evidence": [
                        {"id": "st", "attribute": "stage", "value": "flowering", "unit": "category",
                         "source": "sim_scout", "source_version": "v1", "tier": "checked", "scope": "field1",
                         "observed_at": t, "available_at": t},
                        {"id": "sv", "attribute": "severity", "value": 10, "unit": "percent",
                         "source": "sim_scout", "source_version": "v1", "tier": "checked", "scope": "field1",
                         "observed_at": t, "available_at": t},
                    ],
                    "audit_evidence": [
                        {"id": "ar", "attribute": "rain", "value": i * 3, "unit": "percent",
                         "source": "sim_weather", "source_version": "v1", "tier": "checked", "scope": "zone1",
                         "observed_at": t, "available_at": t, "distance_km": 1, "forecast_from": t, "forecast_until": t + 500},
                        {"id": "ah", "attribute": "humidity", "value": 60, "unit": "percent",
                         "source": "sim_weather", "source_version": "v1", "tier": "checked", "scope": "zone1",
                         "observed_at": t, "available_at": t, "distance_km": 1},
                    ],
                }, headers={**auth, "Idempotency-Key": f"d{i}"}).json()
                run = client.post(f"{scope}/executions", json={
                    "decision_id": dec["id"], "status": "performed", "action_id": dec["action"],
                    "action_version": 1, "executed_at": t + 1, "comparable": True,
                }, headers={**auth, "Idempotency-Key": f"e{i}"}).json()
                when = t + 604_801
                client.post(f"{scope}/outcomes", json={
                    "id": f"obs-{i}", "execution_id": run["id"], "metric_version": dec["decision"]["metric_version"],
                    "revision": 1, "measured_at": when, "available_at": when, "y": 60 + i * 1.5,
                    "unit": "percent", "method": "blinded_sim_day7", "permission": True,
                }, headers={**auth, "Idempotency-Key": f"o{i}"})

            anchor = client.get(f"{scope}/history/acer", headers=auth).json()[-1]
            t = anchor["payload"]["available_at"]
            screened = client.post(f"{scope}/attributions", json={
                "anchor": anchor["id"], "discovery_start": 1_762_000_000, "discovery_end": t - 1,
            }, headers={**auth, "Idempotency-Key": "attr"}).json()
            cand = client.get(f"{scope}/attributions/{screened['id']}/candidate", headers=auth).json()
            util = {"outcome": 75, "action_cost": 0.05, "evidence_cost": 0.05, "risk": 0,
                    "available": True, "prediction": 75, "hard_violations": 0}
            parent_util = {**util, "outcome": 20, "prediction": 20}
            client.post(f"{scope}/promotions", json={
                "attribution": screened["id"],
                "tested_candidate": cand,
                "confirmation": [
                    {"group": f"c-{j}", "time": t + 1, "action_id": "observe", "action_version": 1,
                     "outcome": 100, "parent_prediction": 0, "candidate_prediction": 100,
                     "parent_cost": 0.05, "candidate_cost": 0.05}
                    for j in range(150)
                ],
                "promotion": [
                    {"group": f"p-{j}", "time": t + 2, "parent": parent_util, "candidate": util}
                    for j in range(150)
                ],
            }, headers={**auth, "Idempotency-Key": "prom"})

            rb = client.post(f"{scope}/profile/rollback", json={
                "expected_parent": 2, "target_version": 1, "reason": "Post-promotion deterioration check",
            }, headers={**auth, "Idempotency-Key": "rb1"})
            self.assertEqual(rb.status_code, 200, rb.text)
            self.assertEqual(rb.json()["activated_version"], 3)
            prof = client.get(f"{scope}/profile", headers=auth).json()
            self.assertEqual(prof["active"]["version"], 3)
            self.assertEqual(dict(prof["active"]["payload"]["weights"]), dict(prof["versions"][0]["payload"]["weights"]))
            self.assertIsNotNone(prof["latest_index"])
            self.assertGreaterEqual(len(client.get(f"{scope}/history/index_snapshot", headers=auth).json()), 1)
            dec_history = client.get(f"{scope}/history/decision", headers=auth).json()
            self.assertIn("audit_resource_accounting", dec_history[0]["payload"])
            self.assertEqual(dec_history[0]["payload"]["audit_resource_accounting"]["audit_items"], 2)


if __name__ == "__main__":
    unittest.main()
