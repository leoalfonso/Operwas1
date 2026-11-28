"""Attach candidate outlet identifiers to aggregated SWMM network-cost summaries."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def write_cost_summary_with_candidate_ids(
    cost_summary_csv: str | Path,
    mapping_csv: str | Path,
    output_csv: str | Path,
) -> None:
    """
    Replace outlet IDs in the cost summary with original candidate IDs.

    Parameters
    ----------
    cost_summary_csv : str | Path
        Path to sewer_network_cost_summary.csv
    mapping_csv : str | Path
        Path to outlet_to_candidate_id_mapping.csv
    output_csv : str | Path
        Path to the output CSV to create
    """
    cost_summary_csv = Path(cost_summary_csv)
    mapping_csv = Path(mapping_csv)
    output_csv = Path(output_csv)

    cost_df = pd.read_csv(cost_summary_csv)
    map_df = pd.read_csv(mapping_csv)

    required_map_cols = {"selected_outlet", "candidate_id"}
    missing_map = required_map_cols - set(map_df.columns)
    if missing_map:
        raise ValueError(f"Mapping CSV is missing columns: {sorted(missing_map)}")

    # Build lookup: outlet ID -> candidate ID
    outlet_to_candidate = {
        int(row["selected_outlet"]): int(row["candidate_id"])
        for _, row in map_df.iterrows()
    }

    id_cols = [c for c in cost_df.columns if c.startswith("ID_outlet")]
    if not id_cols:
        raise ValueError("No ID_outlet columns found in cost summary CSV.")

    updated_df = cost_df.copy()

    for col in id_cols:
        def map_value(x):
            if pd.isna(x) or str(x).strip() == "":
                return x
            outlet_id = int(x)
            if outlet_id not in outlet_to_candidate:
                raise ValueError(
                    f"Outlet ID {outlet_id} from column '{col}' not found in mapping CSV."
                )
            return outlet_to_candidate[outlet_id]

        updated_df[col] = updated_df[col].apply(map_value)

    updated_df.to_csv(output_csv, index=False)
    print(f"Wrote: {output_csv}")


if __name__ == "__main__":
    OUTPUT_ROOT = Path(r"../../../../module_3_generated_data/output/subnetworks")

    COST_SUMMARY_CSV = OUTPUT_ROOT / "sewer_network_cost_summary.csv"
    MAPPING_CSV = OUTPUT_ROOT / "outlet_to_candidate_id_mapping.csv"
    OUTPUT_CSV = OUTPUT_ROOT / "sewer_network_cost_summary_with_candidate_ids.csv"

    write_cost_summary_with_candidate_ids(
        cost_summary_csv=COST_SUMMARY_CSV,
        mapping_csv=MAPPING_CSV,
        output_csv=OUTPUT_CSV,
    )