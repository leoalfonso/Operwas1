"""Lookup helpers and data structures for sewer-cost estimation tables."""

# lookup.estimate_cost is the function to use to extract the cost of the networks from a set of outlets,
# to be used in optimisation. It builds on the sewer_network_cost_summary_with_candidate_ids.csv file produced
# by the code in data_generator_swmm_network_costs\run_pipeline.py


from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Literal

import pandas as pd

ApproximationMode = Literal["option2", "option3"]


def _normalize_ids(ids) -> tuple[int, ...]:
    """Return a sorted tuple of integer candidate IDs."""
    return tuple(sorted(int(x) for x in ids))


def _find_id_columns(df: pd.DataFrame) -> list[str]:
    """Return outlet ID columns sorted as ID_outlet1, ID_outlet2, ..."""
    id_cols = [c for c in df.columns if c.startswith("ID_outlet")]
    return sorted(id_cols, key=lambda x: int(x.replace("ID_outlet", "")))


def _extract_row_ids(row: pd.Series, id_cols: list[str]) -> tuple[int, ...]:
    """Extract non-empty candidate IDs from one CSV row."""
    values = []
    for col in id_cols:
        value = row[col]
        if pd.notna(value) and str(value).strip() != "":
            values.append(int(value))
    return _normalize_ids(values)


@dataclass
class SewerCostLookup:
    singles: dict[tuple[int], float]
    pairs: dict[tuple[int, int], float]
    triples: dict[tuple[int, int, int], float]
    pair_corrections: dict[tuple[int, int], float]
    triple_corrections: dict[tuple[int, int, int], float]

    exact_cache: dict[tuple[tuple[int, ...], str, bool], float] = field(default_factory=dict)
    details_cache: dict[tuple[tuple[int, ...], str, bool], dict] = field(default_factory=dict)

    @classmethod
    def from_csv(cls, summary_with_candidate_ids_csv: str | Path) -> "SewerCostLookup":
        """Build the lookup model from sewer_network_cost_summary_with_candidate_ids.csv."""
        df = pd.read_csv(summary_with_candidate_ids_csv)
        id_cols = _find_id_columns(df)

        singles: dict[tuple[int], float] = {}
        pairs: dict[tuple[int, int], float] = {}
        triples: dict[tuple[int, int, int], float] = {}

        for _, row in df.iterrows():
            ids = _extract_row_ids(row, id_cols)
            n = len(ids)
            if n == 0:
                continue

            cost_col = f"cost_ww_network_{n}_outlets"
            if cost_col not in row.index or pd.isna(row[cost_col]):
                continue

            cost = float(row[cost_col])

            if n == 1:
                singles[ids] = cost
            elif n == 2:
                pairs[ids] = cost
            elif n == 3:
                triples[ids] = cost

        pair_corrections: dict[tuple[int, int], float] = {}
        for pair, pair_cost in pairs.items():
            i, j = pair
            if (i,) in singles and (j,) in singles:
                pair_corrections[pair] = pair_cost - singles[(i,)] - singles[(j,)]

        triple_corrections: dict[tuple[int, int, int], float] = {}
        for triple, triple_cost in triples.items():
            i, j, k = triple
            if (i,) not in singles or (j,) not in singles or (k,) not in singles:
                continue

            base = singles[(i,)] + singles[(j,)] + singles[(k,)]
            pair_term = (
                    pair_corrections.get(_normalize_ids((i, j)), 0.0)
                    + pair_corrections.get(_normalize_ids((i, k)), 0.0)
                    + pair_corrections.get(_normalize_ids((j, k)), 0.0)
            )
            triple_corrections[triple] = triple_cost - base - pair_term

        return cls(
            singles=singles,
            pairs=pairs,
            triples=triples,
            pair_corrections=pair_corrections,
            triple_corrections=triple_corrections,
        )

    def clear_cache(self) -> None:
        """Clear memoized evaluations."""
        self.exact_cache.clear()
        self.details_cache.clear()

    def has_exact(self, candidate_ids: list[int] | tuple[int, ...]) -> bool:
        """Return True if an exact value exists for this set (sizes 1, 2, or 3)."""
        ids = _normalize_ids(candidate_ids)
        n = len(ids)
        if n == 1:
            return ids in self.singles
        if n == 2:
            return ids in self.pairs
        if n == 3:
            return ids in self.triples
        return False

    def estimate_cost(
            self,
            candidate_ids: list[int] | tuple[int, ...],
            mode: ApproximationMode = "option2",
            prefer_exact: bool = True,
    ) -> float:
        """Estimate total cost for any number of candidate IDs."""
        ids = _normalize_ids(candidate_ids)
        cache_key = (ids, mode, prefer_exact)

        if cache_key in self.exact_cache:
            return self.exact_cache[cache_key]

        n = len(ids)

        if n == 0:
            self.exact_cache[cache_key] = 0.0
            return 0.0

        if prefer_exact:
            if n == 1 and ids in self.singles:
                self.exact_cache[cache_key] = self.singles[ids]
                return self.singles[ids]
            if n == 2 and ids in self.pairs:
                self.exact_cache[cache_key] = self.pairs[ids]
                return self.pairs[ids]
            if n == 3 and ids in self.triples:
                self.exact_cache[cache_key] = self.triples[ids]
                return self.triples[ids]

        missing_singles = [i for i in ids if (i,) not in self.singles]
        if missing_singles:
            raise ValueError(f"Missing single-outlet costs for candidate IDs: {missing_singles}")

        total = sum(self.singles[(i,)] for i in ids)

        for pair in combinations(ids, 2):
            pair = _normalize_ids(pair)
            total += self.pair_corrections.get(pair, 0.0)

        if mode == "option3":
            for triple in combinations(ids, 3):
                triple = _normalize_ids(triple)
                total += self.triple_corrections.get(triple, 0.0)

        total = float(total)
        self.exact_cache[cache_key] = total
        return total

    def estimate_details(
            self,
            candidate_ids: list[int] | tuple[int, ...],
            mode: ApproximationMode = "option2",
            prefer_exact: bool = True,
    ) -> dict:
        """Return a structured breakdown of the estimate."""
        ids = _normalize_ids(candidate_ids)
        cache_key = (ids, mode, prefer_exact)

        if cache_key in self.details_cache:
            return self.details_cache[cache_key]

        n = len(ids)
        details = {
            "candidate_ids": ids,
            "n_outlets": n,
            "mode": mode,
            "used_exact": False,
            "exact_level": None,
            "base_single_sum": 0.0,
            "pair_correction_sum": 0.0,
            "triple_correction_sum": 0.0,
            "estimated_cost": None,
        }

        if n == 0:
            details["used_exact"] = True
            details["exact_level"] = "empty"
            details["estimated_cost"] = 0.0
            self.details_cache[cache_key] = details
            return details

        if prefer_exact:
            if n == 1 and ids in self.singles:
                details["used_exact"] = True
                details["exact_level"] = "single"
                details["estimated_cost"] = self.singles[ids]
                self.details_cache[cache_key] = details
                return details
            if n == 2 and ids in self.pairs:
                details["used_exact"] = True
                details["exact_level"] = "pair"
                details["estimated_cost"] = self.pairs[ids]
                self.details_cache[cache_key] = details
                return details
            if n == 3 and ids in self.triples:
                details["used_exact"] = True
                details["exact_level"] = "triple"
                details["estimated_cost"] = self.triples[ids]
                self.details_cache[cache_key] = details
                return details

        base = 0.0
        for i in ids:
            key = (i,)
            if key not in self.singles:
                raise ValueError(f"Missing single-outlet cost for candidate ID {i}")
            base += self.singles[key]

        pair_sum = 0.0
        for pair in combinations(ids, 2):
            pair = _normalize_ids(pair)
            pair_sum += self.pair_corrections.get(pair, 0.0)

        triple_sum = 0.0
        if mode == "option3":
            for triple in combinations(ids, 3):
                triple = _normalize_ids(triple)
                triple_sum += self.triple_corrections.get(triple, 0.0)

        details["base_single_sum"] = float(base)
        details["pair_correction_sum"] = float(pair_sum)
        details["triple_correction_sum"] = float(triple_sum)
        details["estimated_cost"] = float(base + pair_sum + triple_sum)

        self.details_cache[cache_key] = details
        return details


if __name__ == "__main__":
    from src.modules.config import SEWER_NETWORK_COST_SUMMARY_CSV_PATH
    SUMMARY_CSV = SEWER_NETWORK_COST_SUMMARY_CSV_PATH

    lookup = SewerCostLookup.from_csv(SUMMARY_CSV)

    print("Single")
    print(lookup.estimate_details([7]))
    print()

    print("Pair")
    print(lookup.estimate_details([7, 19]))
    print()

    print("Triple")
    print(lookup.estimate_details([7, 19, 30]))
    print()

    print("Five outlets, option 2")
    print(lookup.estimate_details([1, 7, 12, 19, 30], mode="option2"))
    print()

    print("Five outlets, option 3")
    print(lookup.estimate_details([1, 7, 12, 19, 30], mode="option3"))
    print()

    print("Cost only:")
    print(lookup.estimate_cost([1, 2, 3, 4, 5, 6, 7, 12, 19, 30], mode="option2"))

    set_c = []
    for c in range(1, 32):
        set_c.append(c)
        print(r"Cost only:", set_c)
        print(lookup.estimate_cost(set_c, mode="option3"))
