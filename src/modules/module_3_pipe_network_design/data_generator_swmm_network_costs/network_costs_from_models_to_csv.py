"""
network_costs_from_models_to_csv.py

Estimate sewer-network costs from stabilized SWMM .inp files.

This script is independent from the design/simulation pipeline. It scans an
existing output/subnetworks folder, reads the final stabilized SWMM models, and
writes one CSV row per outlet-combination.

Cost model
----------
cost_ww_network = sum(length_pipe_d * price_pipe_d) + num_manholes * manhole_cost

Where:
- length_pipe_d = total length of pipes with diameter d
- price_pipe_d = unit cost of commercial pipe diameter d
- num_manholes = model nodes + extra virtual manholes on long pipes
- manhole_cost = 5980 ILS

Manhole rule
------------
- Base manholes are the actual SWMM model nodes (junctions + outfalls).
- For each pipe of length L, add:
      max(ceil(L / 100) - 1, 0)
  extra manholes, so long pipes are virtually split into ~100 m segments.

Expected folder structure
-------------------------
output_root/
    combination_0000_0001_0002/
        outlet_273/
            outlet_273_stabilized.inp
        outlet_317/
            outlet_317_stabilized.inp
        outlet_378/
            outlet_378_stabilized.inp

Output
------
A CSV with columns like:
    ID_outlet1, ID_outlet2, ID_outlet3,
    price_pipes_outlet_1, price_manholes_outlet_1,
    ...
    total_cost_pipes_3_outlets, total_cost_manholes_3_outlets,
    cost_ww_network_3_outlets
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable


COMMERCIAL_DIAMETERS_M = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4]

# Approximate catalog prices in ILS per metre.
# Edit these later with your preferred values.
PIPE_PRICE_ILS_PER_M = {
    0.2: 460.0,
    0.25: 530.0,
    0.3: 600.0,
    0.35: 700.0,
    0.4: 820.0,
    0.45: 950.0,
    0.5: 1100.0,
    0.6: 1450.0,
    0.7: 1850.0,
    0.8: 2300.0,
    0.9: 2850.0,
    1.0: 3450.0,
    1.2: 4900.0,
    1.4: 6000.0
}

MANHOLE_COST_ILS = 5980.0


def normalize_diameter(diameter_m: float, allowed: Iterable[float], tol: float = 1e-6) -> float:
    """Snap a diameter to the closest allowed commercial size."""
    allowed = list(allowed)
    best = min(allowed, key=lambda x: abs(x - diameter_m))
    if abs(best - diameter_m) <= max(tol, 1e-3):
        return best
    return best


def parse_inp_sections(inp_path: Path) -> dict[str, list[str]]:
    """Parse an INP file into section-name -> data lines."""
    sections: dict[str, list[str]] = defaultdict(list)
    current_section = None

    with inp_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(";;"):
                continue
            if line.startswith("[") and line.endswith("]"):
                current_section = line.upper()
                continue
            if current_section is not None:
                sections[current_section].append(line)

    return dict(sections)


def parse_nodes(sections: dict[str, list[str]]) -> set[str]:
    """Return the set of SWMM node IDs from JUNCTIONS and OUTFALLS."""
    nodes: set[str] = set()

    for section_name in ("[JUNCTIONS]", "[OUTFALLS]"):
        for line in sections.get(section_name, []):
            parts = line.split()
            if parts:
                nodes.add(parts[0])

    return nodes


def parse_conduits_and_diameters(
    sections: dict[str, list[str]],
) -> list[dict[str, float | str]]:
    """
    Return conduit records with:
        Link, Length, Diameter_m
    """
    conduits: dict[str, dict[str, float | str]] = {}

    for line in sections.get("[CONDUITS]", []):
        parts = line.split()
        if len(parts) >= 4:
            link = parts[0]
            conduits[link] = {
                "Link": link,
                "Length": float(parts[3]),
            }

    for line in sections.get("[XSECTIONS]", []):
        parts = line.split()
        if len(parts) >= 3:
            link = parts[0]
            if link in conduits:
                conduits[link]["Diameter_m"] = float(parts[2])

    result = []
    for record in conduits.values():
        if "Diameter_m" in record:
            result.append(record)
    return result


def estimate_extra_manholes_from_pipe_lengths(pipe_records: list[dict[str, float | str]]) -> int:
    """
    For each pipe of length L, add max(ceil(L/100)-1, 0) extra manholes.
    """
    extra = 0
    for row in pipe_records:
        length = float(row["Length"])
        extra += max(math.ceil(length / 100.0) - 1, 0)
    return int(extra)


def estimate_model_cost(inp_path: Path) -> dict[str, float | dict]:
    """Estimate pipe cost, manhole cost, and total cost for one stabilized model."""
    sections = parse_inp_sections(inp_path)
    nodes = parse_nodes(sections)
    pipe_records = parse_conduits_and_diameters(sections)

    length_by_diameter: dict[float, float] = defaultdict(float)

    for row in pipe_records:
        length = float(row["Length"])
        diameter = normalize_diameter(float(row["Diameter_m"]), COMMERCIAL_DIAMETERS_M)
        length_by_diameter[diameter] += length

    pipe_cost = 0.0
    for diameter, total_length in length_by_diameter.items():
        unit_price = PIPE_PRICE_ILS_PER_M[diameter]
        pipe_cost += total_length * unit_price

    base_manholes = len(nodes)
    extra_manholes = estimate_extra_manholes_from_pipe_lengths(pipe_records)
    num_manholes = base_manholes + extra_manholes
    manhole_cost = num_manholes * MANHOLE_COST_ILS

    return {
        "pipe_cost": pipe_cost,
        "manhole_cost": manhole_cost,
        "total_cost": pipe_cost + manhole_cost,
        "num_nodes": float(base_manholes),
        "num_extra_manholes": float(extra_manholes),
        "num_manholes_total": float(num_manholes),
        "length_by_diameter": dict(length_by_diameter),
    }


def find_best_model_file(outlet_folder: Path) -> Path | None:
    """Use the final SWMM model, even if sizing reached its limits."""

    for pattern in ("*_stabilized.inp", "*_maxiter.inp"):
        models = sorted(outlet_folder.glob(pattern))
        if models:
            return models[0]

    return None


def outlet_id_from_folder(folder: Path) -> str:
    """Extract outlet id from folder name like outlet_273."""
    name = folder.name
    if name.startswith("outlet_"):
        return name.replace("outlet_", "")
    return name


def build_output_row(combination_folder: Path) -> dict[str, float | str]:
    """
    Build one CSV row for one combination folder.
    """
    outlet_folders = sorted([p for p in combination_folder.iterdir() if p.is_dir()])
    outlet_ids: list[str] = []
    per_outlet_costs: list[dict[str, float | dict]] = []

    for outlet_folder in outlet_folders:
        model_path = find_best_model_file(outlet_folder)
        if model_path is None:
            continue

        outlet_ids.append(outlet_id_from_folder(outlet_folder))
        per_outlet_costs.append(estimate_model_cost(model_path))

    n = len(outlet_ids)
    row: dict[str, float | str] = {}

    for i, outlet_id in enumerate(outlet_ids, start=1):
        row[f"ID_outlet{i}"] = outlet_id
        row[f"price_pipes_outlet_{i}"] = round(float(per_outlet_costs[i - 1]["pipe_cost"]), 2)
        row[f"price_manholes_outlet_{i}"] = round(float(per_outlet_costs[i - 1]["manhole_cost"]), 2)

    total_cost_pipes = sum(float(x["pipe_cost"]) for x in per_outlet_costs)
    total_cost_manholes = sum(float(x["manhole_cost"]) for x in per_outlet_costs)
    total_cost_network = total_cost_pipes + total_cost_manholes

    row[f"total_cost_pipes_{n}_outlets"] = round(total_cost_pipes, 2)
    row[f"total_cost_manholes_{n}_outlets"] = round(total_cost_manholes, 2)
    row[f"cost_ww_network_{n}_outlets"] = round(total_cost_network, 2)

    return row


def write_cost_summary_csv(output_root: Path, output_csv: Path) -> None:
    """
    Scan all combination folders and write the cost summary CSV.
    """
    rows = []
    all_columns: set[str] = set()

    for combination_folder in sorted(output_root.iterdir()):
        if not combination_folder.is_dir():
            continue
        if not combination_folder.name.startswith("combination_"):
            continue

        row = build_output_row(combination_folder)
        if not row:
            continue

        rows.append(row)
        all_columns.update(row.keys())

    def sort_key(col: str) -> tuple[int, str]:
        if col.startswith("ID_outlet"):
            return (0, col)
        if col.startswith("price_pipes_outlet_"):
            return (1, col)
        if col.startswith("price_manholes_outlet_"):
            return (2, col)
        if col.startswith("total_cost_pipes_"):
            return (3, col)
        if col.startswith("total_cost_manholes_"):
            return (4, col)
        if col.startswith("cost_ww_network_"):
            return (5, col)
        return (6, col)

    fieldnames = sorted(all_columns, key=sort_key)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    OUTPUT_ROOT = Path(r"../../../../module_3_generated_data/output/subnetworks")
    OUTPUT_CSV = OUTPUT_ROOT / "sewer_network_cost_summary.csv"

    write_cost_summary_csv(OUTPUT_ROOT, OUTPUT_CSV)
    print(f"Wrote cost summary to: {OUTPUT_CSV}")
