import unittest
import sqlite3
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.patent_v3.api import make_app

TOKEN = "agronexus-local-test-operator-000"
SCOPE = "/patent/v3/pilot"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def evidence(attribute, value, unit, t, ident=None):
    source, scope = {
        "stage": ("sim_scout", "field1"), "severity": ("sim_scout", "field1"),
        "rain": ("sim_weather", "zone1"), "humidity": ("sim_weather", "zone1"),
    }[attribute]
    result = {"id": ident or attribute, "attribute": attribute, "value": value, "unit": unit,
              "source": source, "source_version": "v1", "tier": "checked",
              "scope": scope, "observed_at": t, "available_at": t}
    if attribute in {"rain", "humidity"}:
        result["distance_km"] = 1
    if attribute == "rain":
        result.update(forecast_from=t, forecast_until=t+500)
    return result


def decision_body(t, index, optional_rain=11):
    return {"field": "field1", "zone": "zone1", "group": f"group-{index}",
            "decided_at": t, "evidence_cutoff": t, "target_at": t,
            "evidence": [evidence("stage", "flowering", "category", t),
                         evidence("severity", 10, "percent", t)],
            "audit_evidence": [evidence("rain", optional_rain, "percent", t, "audit-rain"),
                               evidence("humidity", 60, "percent", t, "audit-humidity")]}


class PatentAPI(unittest.TestCase):
    def setUp(self):
        self.ctx = TestClient(make_app(":memory:", TOKEN))
        self.client = self.ctx.__enter__()

    def tearDown(self):
        self.ctx.__exit__(None, None, None)

    def post(self, path, body, key, status=200):
        r = self.client.post(path, json=body, headers={**AUTH, "Idempotency-Key": key})
        self.assertEqual(r.status_code, status, r.text)
        return r.json()

    def read(self, path, status=200):
        r = self.client.get(path, headers=AUTH)
        self.assertEqual(r.status_code, status, r.text)
        return r.json()

    def episode(self, index, value, optional_rain=11):
        t = 1_762_000_000 + index * 700_000
        dec = self.post(SCOPE+"/decisions", decision_body(t, index, optional_rain), f"d{index}")
        self.assertEqual(dec["status"], "recommendation", dec)
        run = self.post(SCOPE+"/executions", {
            "decision_id": dec["id"], "status": "performed", "action_id": dec["action"],
            "action_version": 1, "executed_at": t+1, "comparable": True,
        }, f"e{index}")
        when = t+604_801
        body = {"id": f"observation-{index}", "execution_id": run["id"], "metric_version": dec["decision"]["metric_version"],
                "revision": 1, "measured_at": when, "available_at": when, "y": value, "unit": "percent",
                "method": "blinded_sim_day7", "permission": True}
        result = self.post(SCOPE+"/outcomes", body, f"o{index}")
        return dec, run, body, result

    def test_auth_isolation_incomplete_evidence_and_exact_retry(self):
        self.assertEqual(self.client.get(SCOPE+"/profile").status_code, 401)
        body = decision_body(1_760_000_000, 0)
        body["evidence"].pop()
        result = self.post(SCOPE+"/decisions", body, "d")
        self.assertEqual(result["status"], "defer")
        self.assertEqual(result, self.post(SCOPE+"/decisions", body, "d"))
        body["group"] = "different"
        self.post(SCOPE+"/decisions", body, "d", status=409)
        self.read("/patent/v3/other/history/decision/"+result["id"], status=404)
        self.assertEqual(self.read(SCOPE+"/history/decision")[0]["payload"], result)

    def test_outcome_retry_revision_invalidation_and_locked_cutoff(self):
        dec, run, data, first = self.episode(1, 72)
        self.assertTrue(first["relationship_admission"])
        self.assertEqual(first, self.post(SCOPE+"/outcomes", data, "o1"))
        self.assertEqual(first, self.post(SCOPE+"/outcomes", data, "different-key"))
        rev = dict(data, id="revision-2", revision=2, permission=False, y=None, available_at=data["available_at"]+1)
        latest = self.post(SCOPE+"/outcomes", rev, "revoke")
        self.assertFalse(latest["relationship_admission"])
        self.assertEqual(len(self.read(SCOPE+"/history/acer")), 2)
        self.assertEqual(len(self.read(f"{SCOPE}/history/acer?cutoff={first['seq']}")), 1)
        self.assertEqual(self.read(SCOPE+"/history/decision/"+dec["id"])["payload"], dec)

    def test_attribution_and_rejected_then_successful_promotion_in_independent_scopes(self):
        for i in range(1, 23):
            self.episode(i, 60+i*1.5, optional_rain=i*3)
        anchor = self.read(SCOPE+"/history/acer")[-1]
        baseline = self.read(SCOPE+"/profile")["active"]
        self.assertEqual(baseline["version"], 1)
        t = anchor["payload"]["available_at"]
        screened = self.post(SCOPE+"/attributions", {"anchor": anchor["id"],
                              "discovery_start": 1_762_000_000, "discovery_end": t-1}, "screen")
        self.assertEqual(screened["receiver"], "rain", screened)
        candidate = self.read(SCOPE+"/attributions/"+screened["id"]+"/candidate")
        self.assertAlmostEqual(dict(candidate["weights"])["rain"], .34)
        self.assertEqual(self.read(SCOPE+"/profile")["active"], baseline)

        def utility(outcome):
            return {"outcome": outcome, "action_cost": .05, "evidence_cost": .05,
                    "risk": 0, "available": True, "prediction": outcome, "hard_violations": 0}
        inputs = {"attribution": screened["id"], "tested_candidate": candidate,
            "confirmation": [{"group": f"confirm-{j}", "time": t+1, "action_id": "observe", "action_version": 1, "outcome": 100,
                              "parent_prediction": 0, "candidate_prediction": 100,
                              "parent_cost": .05, "candidate_cost": .05} for j in range(150)],
            "promotion": [{"group": f"validate-{j}", "time": t+2, "parent": utility(20),
                           "candidate": utility(75)} for j in range(150)]}
        bad = dict(inputs, confirmation=inputs["confirmation"]+[inputs["confirmation"][0]])
        self.post(SCOPE+"/promotions", bad, "bad", status=422)
        unexpected = dict(inputs, tested_candidate={**candidate, "weights": [["rain", .5]]})
        self.post(SCOPE+"/promotions", unexpected, "wrong", status=422)
        accepted = self.post(SCOPE+"/promotions", inputs, "promote")
        self.assertEqual(accepted["status"], "promoted_offline", accepted["status"])
        self.assertEqual(accepted, self.post(SCOPE+"/promotions", inputs, "promote"))
        self.assertEqual(self.read(SCOPE+"/profile")["active"]["version"], 2)
        self.assertEqual(len(self.read(SCOPE+"/history/promotion")), 1)
        after = self.post(SCOPE+"/decisions", decision_body(t+3, 99), "after")
        self.assertEqual(after["erp"]["version"], 2)
        self.assertEqual(after["decision"]["erp_version"], 2)


    def test_refuses_existing_unrelated_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.sqlite3"
            conn = sqlite3.connect(file)
            conn.execute("CREATE TABLE legacy_records (id INTEGER)")
            conn.close()
            with self.assertRaisesRegex(RuntimeError, "unrelated tables"):
                with TestClient(make_app(file, TOKEN)):
                    pass
            conn = sqlite3.connect(file)
            self.assertEqual(conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(),
                             [("legacy_records",)])
            conn.close()

    def test_api_restarts_without_losing_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "research.sqlite3"
            with TestClient(make_app(file, TOKEN)) as one:
                response = one.post(SCOPE + "/decisions", json=decision_body(1_760_000_000, 1),
                                    headers={**AUTH, "Idempotency-Key": "disk"})
                self.assertEqual(response.status_code, 200, response.text)
                dec = response.json()
            with TestClient(make_app(file, TOKEN)) as two:
                response = two.get(SCOPE + "/history/decision/" + dec["id"], headers=AUTH)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["payload"], dec)


if __name__ == "__main__":
    unittest.main()
