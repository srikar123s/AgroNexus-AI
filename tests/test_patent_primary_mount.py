"""Verify the primary entry point's routing and the shared FastAPI lifespan."""
from pathlib import Path
import ast
import os
from unittest.mock import patch
import unittest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.patent_v3.api import make_app

class PrimaryMountTest(unittest.TestCase):
    def test_canonical_app_hosts_routes_and_lifespan(self):
        primary = FastAPI()
        primary.include_router(make_app(":memory:", "test-agronexus-patent-included-xxx").router)
        with TestClient(primary) as test:
            assert test.get("/patent/v3/check/profile").status_code == 401
            profile = test.get("/patent/v3/check/profile", headers={
                "Authorization":"Bearer test-agronexus-patent-included-xxx"
            })
            self.assertEqual(profile.status_code, 200, profile.text)
            self.assertEqual(profile.json()["configuration"]["scope"]["environment"], "simulation")

    def test_checkout_main_has_no_v2_write_engine_imports(self):
        tree = ast.parse(Path("backend/main.py").read_text(encoding="utf-8"))
        imports = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertNotIn("services.adaptive_engine", imports)
        self.assertNotIn("services.benchmark", imports)
        funcs = {n.name:n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for stale in ("make_decision", "submit_outcome", "execute_benchmarks", "execute_research_benchmark"):
            self.assertIsInstance(funcs[stale].body[0], ast.Raise)
        for survivor in ("list_decisions", "get_decision_detail", "get_acer_ledger", "check_plant_health",
                         "get_crop_advice", "start_cultivation"):
            self.assertIn(survivor, funcs)
