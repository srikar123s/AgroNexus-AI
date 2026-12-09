"""Tests of the patent profile through its numerical entry point (no provider or live DB)."""
import dataclasses
import unittest

from backend.patent_v3.algorithm_profile import load_profile, ref


class PatentProfileTest(unittest.TestCase):
    def setUp(self):
        self.p = load_profile()
        self.scope = ref.EvidenceContext("my_field", "weather_zone", 1000, 10, 1500)
        w = {k: v["weight"] for k, v in self.p["optional"].items()}
        self.erp = ref.ERP(1, tuple(sorted(w.items())), frozenset(w), 0, 0)
        self.partition = (self.p["profile_id"], "tenant", "tomato", "observe", 1, self.p["scope"]["metric"])

    def e(self, key, value, unit):
        if key in ("rain", "humidity"):
            src, scope = "sim_weather", "weather_zone"
        elif key == "soil_moisture":
            src, scope = "sim_soil", "my_field"
        else:
            src, scope = "sim_scout", "my_field"
        args = {"forecast_from": 1000, "forecast_until": 1700} if key == "rain" else {}
        return ref.Evidence(key, key, value, unit, src, "1", "checked", scope, 1000, 1000, 10,
                            distance_km=0, **args)

    def test_document_constants_and_normalization(self):
        p = self.p
        self.assertEqual([p["core"][k]["weight"] for k in ("stage", "severity")], [0.60, 0.40])
        self.assertEqual([p["optional"][k]["weight"] for k in ("humidity", "rain", "soil_moisture")],
                         [0.50, 0.30, 0.20])
        self.assertEqual([p["core_threshold"], p["optional_threshold"]], [.80, .65])
        self.assertEqual([p["geometry"][k] for k in ("eta","sigma","sigma_ref","k","radius","prior_strength","illustrative_prior")],
                         [.4,.3,.3,50,.60,2,60])
        self.assertEqual(ref.a0_grade(self.e("rain",1,"percent"), self.scope,p).value,.01)
        item = self.e("soil_moisture",0,"percent")
        self.assertEqual(ref.a0_grade(item,self.scope,p).value,0)
        self.assertIsNone(ref.a0_grade(dataclasses.replace(item, unit="mm"),self.scope,p).value)
        self.assertIsNone(ref.a0_grade(dataclasses.replace(item, available_seq=0),self.scope,p).value)

    def test_mandatory_evidence_acquired_before_optional(self):
        i = (self.e("stage","flowering","category"),)
        deliveries = (
            ref.RecordedDelivery(ref.Offer("core", (("severity",1),), .04, 1),
                                 (self.e("severity",30,"percent"),)),
            ref.RecordedDelivery(ref.Offer("optional", (("humidity",1),), .01, 1),
                                 (self.e("humidity",50,"percent"),)),
        )
        r, context, chosen, estimates, _ = ref.a0_to_a3(i,deliveries,self.scope,"tenant",(),0,
                                                 {self.partition:60},self.erp,0,self.p)
        self.assertEqual([x[0] for x in r.calls],["core","optional"])
        self.assertEqual(r.readiness.pathway,"basic")
        self.assertEqual(chosen,"observe")
        self.assertEqual(estimates[chosen].reason,"prior_only")
        self.assertEqual(dict(context)["severity"],.30)

    def test_reference_metric_not_changed_by_erp(self):
        left = (("stage","flowering"),("severity",.2),("rain",.1))
        right = (("stage","flowering"),("severity",.4),("rain",.4))
        r = ("stage","severity")
        a = r + ("rain",)
        w1,w2 = {"rain":.3,"humidity":.5},{"rain":.0,"humidity":.8}
        self.assertEqual(ref.a2_distance2(left,right,r,w1,self.p,"reference"),
                         ref.a2_distance2(left,right,r,w2,self.p,"reference"))
        self.assertNotEqual(ref.a2_distance2(left,right,a,w1,self.p,"adie"),
                            ref.a2_distance2(left,right,a,w2,self.p,"adie"))

    def test_cnda_has_separate_observation_and_group_minima(self):
        core = (("stage","flowering"),("severity",.3))
        anchor = ref.Case("current",1,90,"anchor",self.partition,core,60,0)
        rows = tuple(ref.Case(str(i),1,i+1,f"group-{i%5}",self.partition,
                              core+(("rain",i/20),),50+i,2*i) for i in range(20))
        result = ref.a5_screen(anchor,"rain",rows,self.p)
        self.assertTrue(result.supported)
        self.assertEqual(len(result.groups),5)
        self.assertFalse(ref.a5_screen(anchor,"rain",rows[:-1],self.p).supported)
        self.assertFalse(ref.a5_screen(dataclasses.replace(anchor,residual_ref=None),"rain",rows,self.p).supported)

    def test_reference_unavailable_does_not_block_relationship_history(self):
        q = (("stage","flowering"),("severity",.3))
        d = ref.Decision("d",self.partition,"tenant","g",q,0,1000,1,self.p["scope"]["metric"],60,None)
        e = ref.Execution("e","d","performed","observe",1,1100,True)
        m = 1100 + 7*86400
        o = ref.Outcome("o","e",self.p["scope"]["metric"],1,m,70,"percent","blinded_sim_day7",True)
        ledger = ref.OfflineLedger()
        result = ledger.a4_record("request",d,e,o,m,1,self.p)
        self.assertTrue(result.eligible)
        self.assertFalse(result.reference_eligible)
        self.assertEqual(result.deviation_live,10)
        self.assertIsNone(result.deviation_ref)
        self.assertEqual(ref.visible_cases(ledger.cases("tenant"),1)[0].y,70)
        ledger.a4_record("correction",d,e,dataclasses.replace(o,id="o2",revision=2,permission=False),m+1,2,self.p)
        self.assertEqual(len(ref.visible_cases(ledger.cases("tenant"),1)),1)
        self.assertEqual(len(ref.visible_cases(ledger.cases("tenant"),2)),0)

    def test_mass_preserving_bounded_transfer(self):
        candidate = ref.a6_transfer(self.erp,"rain","humidity",self.p)
        self.assertEqual(candidate.version,2)
        self.assertAlmostEqual(candidate.spent,.04)
        self.assertAlmostEqual(sum(dict(candidate.weights).values()),1)
        self.assertEqual(dict(candidate.weights)["soil_moisture"],.2)
        self.assertAlmostEqual(dict(candidate.weights)["rain"],.34)
        self.assertAlmostEqual(dict(candidate.weights)["humidity"],.46)

    def test_promotion_demands_measured_coverage_and_cost(self):
        candidate = ref.a6_transfer(self.erp,"rain","humidity",self.p)
        dis = ref.Block(1,2,frozenset({"d"}))
        conf = ref.Block(3,4,frozenset(f"c{x}" for x in range(1000)))
        prom = ref.Block(5,6,frozenset(f"p{x}" for x in range(1000)))
        assoc = ref.Association(.8,("d",),1,True)
        args=(self.erp,1,"rain","humidity",candidate,assoc,dis,conf,prom,
              {x:.9 for x in conf.groups},{x:.9 for x in prom.groups},
              {x:.8 for x in prom.groups},0,self.p)
        self.assertEqual(ref.a6_promote(*args)[1],"coverage_or_resource_gate_failed")
        self.assertEqual(ref.a6_promote(*args,coverage_delta=0,cost_delta=0)[1],"forecast_loss_gate_failed")
        self.assertEqual(ref.a6_promote(*args,coverage_delta=0,cost_delta=0,forecast_loss_delta=0),
                         (candidate,"promoted_offline"))


if __name__ == "__main__":
    unittest.main()
