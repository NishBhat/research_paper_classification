# Academic Integrity, Plagiarism & Citation Ranking Standards

- Plagiarism Similarity Ceiling: Studies must maintain plagiarism_pct <= 15.0% to qualify for publication and production synthesis; any study above 15.0% is flagged as high_plagiarism_flag.
- Critical Plagiarism Rejection: Studies exceeding 25.0% plagiarism similarity are disqualified regardless of latency_ms or f1_score performance.
- Citation Impact Tiers: High-impact studies are defined as citation_count >= 50, moderate-impact studies have 20 to 49 citations, and emerging studies have fewer than 20 citations.
- Composite Integrity & Impact Ranking: Qualifying papers are ranked primarily by lowest plagiarism_pct (ascending) and secondarily by highest citation_count (descending), followed by highest f1_score.
- Missing Integrity Metadata Handling: Legacy records lacking plagiarism_pct or citation_count fields default to neutral verification status without crashing screening tools.