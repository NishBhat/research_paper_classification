"""Read all ESP32 telemetry records and generate grouped Markdown reports in out/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _format_table(records: list[dict[str, Any]]) -> str:
    if not records:
        return "_No nodes matched this condition._\n"

    lines = [
        "| Node | Temp (°C) | Voltage (V) | Status |",
        "| --- | ---: | ---: | --- |",
    ]
    for r in records:
        lines.append(
            f"| {r['node']} | {r['temp_c']:.1f} | {r['vbus_v']:.2f} | {r['status']} |"
        )
    return "\n".join(lines) + "\n"


def generate_reports(base_dir: Path) -> Path:
    log_path = base_dir / "data" / "iot_sensor_log.json"
    out_dir = base_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = json.loads(log_path.read_text(encoding="utf-8"))

    critical = [r for r in records if r["temp_c"] > 50 and r["vbus_v"] > 5.5]
    high_temp = [r for r in records if r["temp_c"] > 50]
    high_voltage = [r for r in records if r["vbus_v"] > 5.5]

    (out_dir / "critical_nodes.md").write_text(
        f"# Critical ESP32 Nodes (Temp > 50°C AND Voltage > 5.5V)\n\n"
        f"**Count:** {len(critical)} / {len(records)}\n\n"
        + _format_table(critical),
        encoding="utf-8",
    )

    (out_dir / "high_temp_nodes.md").write_text(
        f"# High Temperature ESP32 Nodes (Temp > 50°C)\n\n"
        f"**Count:** {len(high_temp)} / {len(records)}\n\n"
        + _format_table(high_temp),
        encoding="utf-8",
    )

    (out_dir / "high_voltage_nodes.md").write_text(
        f"# High Voltage ESP32 Nodes (Voltage > 5.5V)\n\n"
        f"**Count:** {len(high_voltage)} / {len(records)}\n\n"
        + _format_table(high_voltage),
        encoding="utf-8",
    )

    summary_path = out_dir / "audit_report.md"
    summary_path.write_text(
        "# ESP32 Telemetry Audit Report\n\n"
        f"- **Total Nodes Scanned:** {len(records)}\n"
        f"- **Critical (Temp > 50°C & Voltage > 5.5V):** {len(critical)}\n"
        f"- **High Temperature (Temp > 50°C):** {len(high_temp)}\n"
        f"- **High Voltage (Voltage > 5.5V):** {len(high_voltage)}\n\n"
        "## 1. Critical Nodes (High Temp + High Voltage)\n\n"
        + _format_table(critical)
        + "\n## 2. High Temperature Nodes (> 50°C)\n\n"
        + _format_table(high_temp)
        + "\n## 3. High Voltage Nodes (> 5.5V)\n\n"
        + _format_table(high_voltage),
        encoding="utf-8",
    )

    return out_dir


if __name__ == "__main__":
    out = generate_reports(Path(__file__).resolve().parent)
    print(f"Generated ESP32 reports in {out}")
