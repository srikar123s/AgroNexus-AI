"""Run a local deterministic API smoke demo without using any field data."""
from datetime import datetime, timezone
import json
import os
from urllib.request import Request, urlopen
from uuid import uuid4

token = os.environ["AGRONEXUS_PATENT_TOKEN"]
base = os.environ.get("AGRONEXUS_BASE_URL", "http://127.0.0.1:8000").rstrip("/") + "/patent/v3/demo-" + uuid4().hex[:10]


def post(path, body, key):
    req = Request(base + path, data=json.dumps(body).encode(),
                  headers={"Authorization": "Bearer " + token, "Content-Type": "application/json",
                           "Idempotency-Key": key})
    with urlopen(req, timeout=10) as response:
        return json.load(response)


t = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
evidence = [
    {"id": name, "attribute": name, "value": value, "unit": unit, "source": "sim_scout",
     "source_version": "fixture-v1", "tier": "checked", "scope": "simulated-field",
     "observed_at": t, "available_at": t}
    for name, value, unit in [("stage", "flowering", "category"), ("severity", 10, "percent")]
]
decision = post("/decisions", {
    "field": "simulated-field", "zone": "simulated-zone", "group": "simulated-group",
    "decided_at": t, "evidence_cutoff": t, "target_at": t, "evidence": evidence,
}, "decision-1")
assert decision["status"] == "recommendation", decision
execution = post("/executions", {
    "decision_id": decision["id"], "status": "performed", "action_id": decision["action"],
    "action_version": 1, "executed_at": t, "comparable": True,
}, "execution-1")
outcome = post("/outcomes", {
    "id": "outcome-1", "execution_id": execution["id"], "metric_version": decision["decision"]["metric_version"],
    "revision": 1, "measured_at": t+604800, "available_at": t+604800, "y": 72,
    "method": "blinded_sim_day7", "permission": True, "unit": "percent",
}, "outcome-1")
assert outcome["relationship_admission"] and outcome["erp_status"].startswith("held")
print(json.dumps({"scope": base.rsplit("/", 1)[-1], "decision": decision["action"],
                  "relationship_admission": outcome["relationship_admission"], "erp": outcome["erp_status"],
                  "synthetic": True}, indent=2))
