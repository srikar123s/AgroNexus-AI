"""Workstream 2: Shared Agro-SLM, Hybrid Agricultural RAG, and 10-Agent Orchestrator.

Preserves ADIE-1, A0-A6, ACER, CNDA, ERP, outcome_normalization_v1.json, and all
validated ML models. Agents retrieve, synthesize, cite, and coordinate authoritative
tool outputs without fabricating evidence or modifying rankings/weights.
"""
from src.agro_agents.agents import (
    AGENT_CONTRACTS,
    MasterOrchestratorAgent,
)
from src.agro_agents.agro_slm import AgroSLMService, get_shared_slm
from src.agro_agents.knowledge_rag import AgriculturalRAG, get_shared_rag

__all__ = [
    "AGENT_CONTRACTS",
    "MasterOrchestratorAgent",
    "AgroSLMService",
    "get_shared_slm",
    "AgriculturalRAG",
    "get_shared_rag",
]
