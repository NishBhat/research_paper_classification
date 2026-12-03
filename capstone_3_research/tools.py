"""Capstone 3 (Research): Sandboxed multi-dimensional literature benchmark tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb


def _safe_path(workdir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Path must be a non-empty string.")
    base = workdir.resolve()
    target = (base / rel_path).resolve()
    if base not in target.parents and target != base:
        raise PermissionError("Path escapes workspace.")
    return target


def _is_valid_number(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return not (math.isnan(float(val)) or math.isinf(float(val)))


def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        target = _safe_path(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict:
    try:
        target = _safe_path(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or not row.get("paper_id"):
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            lat = row.get("latency_ms")
            f1 = row.get("f1_score")
            if not (_is_valid_number(lat) and _is_valid_number(f1)):
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "NaN_or_non_numeric"})
                continue
            if float(lat) < 0.0 or not (0.0 <= float(f1) <= 1.0):
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "out_of_bounds_metric"})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_standards(workdir: Path, query_text: str) -> dict:
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": False, "error": "ValueError", "detail": "query_text must be non-empty."}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(3, col.count()), include=["documents", "distances"])
        return {
            "ok": True,
            "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])],
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        target = _safe_path(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def rank_integrity_and_citations(
    workdir: Path,
    filepath: str = "data/paper_abstracts.json",
    max_similarity_pct: float = 15.0,
    critical_similarity_pct: float = 25.0,
    reference_year: int = 2026,
) -> dict:
    """Evaluate valid studies across Integrity, Research Impact (citations/yr), and Quality/TRL dimensions."""
    loaded = read_papers(workdir, filepath)
    if not loaded.get("ok"):
        return loaded

    ranked, flagged, invalid_integrity = [], [], []
    for row in loaded["records"]:
        pid = row["paper_id"]
        sim = row.get("plagiarism_pct")
        cites = row.get("citation_count")
        retracted = bool(row.get("retracted", False))

        has_sim = _is_valid_number(sim)
        has_cites = _is_valid_number(cites)

        if (has_sim and (float(sim) < 0.0 or float(sim) > 100.0)) or (has_cites and float(cites) < 0.0):
            invalid_integrity.append({"paper_id": pid, "reason": "out_of_bounds_integrity_or_citation_metric"})
            continue

        sim_val = float(sim) if has_sim else None
        cite_val = int(cites) if has_cites else None
        year_val = int(row["year"]) if _is_valid_number(row.get("year")) else None
        age_years = max(1, (reference_year - year_val + 1)) if year_val else None
        citations_per_year = round(cite_val / age_years, 2) if (cite_val is not None and age_years) else None

        if cite_val is None:
            impact_tier = "unverified_legacy"
        elif cite_val >= 50 or (citations_per_year is not None and citations_per_year >= 25.0):
            impact_tier = "high_impact"
        elif cite_val >= 20:
            impact_tier = "moderate_impact"
        else:
            impact_tier = "emerging"

        entry = {
            "paper_id": pid,
            "title": row.get("title", ""),
            "technical": {"latency_ms": float(row["latency_ms"]), "f1_score": float(row["f1_score"])},
            "integrity": {"similarity_pct": sim_val, "retracted": retracted},
            "impact": {"citation_count": cite_val, "citations_per_year": citations_per_year, "impact_tier": impact_tier},
            "quality": {
                "reproducibility": row.get("reproducibility", "unverified_legacy"),
                "trl": int(row["trl"]) if _is_valid_number(row.get("trl")) else None,
            },
        }

        if retracted:
            entry["integrity"]["status"] = "retracted_disqualified"
            flagged.append(entry)
        elif sim_val is not None and sim_val > critical_similarity_pct:
            entry["integrity"]["status"] = "critical_similarity_disqualified"
            flagged.append(entry)
        elif sim_val is not None and sim_val > max_similarity_pct:
            entry["integrity"]["status"] = "high_similarity_review_required"
            flagged.append(entry)
        else:
            entry["integrity"]["status"] = "verified" if sim_val is not None else "legacy_unverified_metadata"
            ranked.append(entry)

    ranked.sort(
        key=lambda r: (
            r["integrity"]["similarity_pct"] if r["integrity"]["similarity_pct"] is not None else 999.0,
            -(r["impact"]["citations_per_year"] or 0.0),
            -r["technical"]["f1_score"],
        )
    )
    return {
        "ok": True,
        "ranked_studies": ranked,
        "flagged_studies": flagged,
        "quarantined_integrity": invalid_integrity,
        "disclaimer": "Demo/synthetic dataset; similarity thresholds are illustrative screening rules requiring human review.",
    }


def compute_pareto_frontier(
    workdir: Path,
    filepath: str = "data/paper_abstracts.json",
    max_latency_ms: float = 50.0,
    min_f1_score: float = 0.85,
) -> dict:
    """Identify Pareto-optimal studies (minimizing latency_ms, maximizing f1_score) within SLA limits."""
    loaded = read_papers(workdir, filepath)
    if not loaded.get("ok"):
        return loaded

    candidates = [
        r for r in loaded["records"]
        if float(r["latency_ms"]) <= max_latency_ms and float(r["f1_score"]) >= min_f1_score
    ]
    pareto_optimal, dominated = [], []
    for a in candidates:
        lat_a, f1_a = float(a["latency_ms"]), float(a["f1_score"])
        is_dominated = any(
            (float(b["latency_ms"]) <= lat_a and float(b["f1_score"]) >= f1_a)
            and (float(b["latency_ms"]) < lat_a or float(b["f1_score"]) > f1_a)
            for b in candidates
            if b["paper_id"] != a["paper_id"]
        )
        summary = {
            "paper_id": a["paper_id"],
            "title": a.get("title", ""),
            "latency_ms": lat_a,
            "f1_score": f1_a,
            "tier": "Tier-1_RealTime" if (lat_a <= 15.0 and f1_a >= 0.90) else "Tier-2_StandardEdge",
        }
        if is_dominated:
            dominated.append(summary)
        else:
            pareto_optimal.append(summary)

    pareto_optimal.sort(key=lambda x: x["latency_ms"])
    return {
        "ok": True,
        "qualified_count": len(candidates),
        "pareto_frontier": pareto_optimal,
        "dominated_qualified": dominated,
    }


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "rank_integrity_and_citations": rank_integrity_and_citations,
    "compute_pareto_frontier": compute_pareto_frontier,
}