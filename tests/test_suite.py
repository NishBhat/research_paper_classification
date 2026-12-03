"""Unified student test suite covering Day 2 RAG and Day 4 Track 3 Literature Benchmark Agent."""

from __future__ import annotations

from pathlib import Path
from ingest import chunk_text, ingest_directory
from query import REFUSAL_MSG, retrieve_context, synthesize_answer
from capstone_3_research.tools import (
    TOOL_REGISTRY,
    compute_pareto_frontier,
    rank_integrity_and_citations,
    read_papers,
)


def test_rag_pipeline_and_refusal(tmp_path: Path):
    kb = Path(__file__).resolve().parent.parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    count = ingest_directory(kb_dir=kb, db_dir=db)
    assert count > 0

    hits = retrieve_context("What is the maximum drain-source voltage Vds of IRF540N MOSFET?", db_dir=db)
    assert hits and hits[0]["source"] == "irf540n_mosfet.md"
    assert "[irf540n_mosfet.md]" in synthesize_answer("Max Vds of IRF540N?", hits, mock_llm=True)

    ood_hits = retrieve_context("How do I bake a chocolate sourdough cake at 350 degrees?", db_dir=db)
    assert ood_hits == []
    assert synthesize_answer("How do I bake a cake?", ood_hits, mock_llm=True) == REFUSAL_MSG


def test_capstone_tools_and_pareto(tmp_path: Path):
    assert len(TOOL_REGISTRY) >= 6
    data_src = Path(__file__).resolve().parent.parent / "capstone_3_research" / "data"
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    for f in data_src.iterdir():
        (tmp_path / "data" / f.name).write_bytes(f.read_bytes())

    pareto = compute_pareto_frontier(tmp_path, "data/paper_abstracts.json")
    assert pareto["ok"] is True
    assert len(pareto["pareto_frontier"]) >= 3

    integrity = rank_integrity_and_citations(tmp_path, "data/paper_abstracts.json")
    assert integrity["ok"] is True
    assert any(f["paper_id"] == "ECE-2026-208" for f in integrity["flagged_studies"])

    guard = read_papers(tmp_path, "../../.env")
    assert guard["ok"] is False and guard["error"] == "PermissionError"