# Operwas

**OPtimisation, Exploration, and Research of regional WAStewater treatment locations**

Operwas is a GIS-based research tool for exploring regional, decentralised wastewater collection, treatment and treated-water reuse alternatives. It searches combinations of candidate treatment plants (TPs) and, when enabled, pumping stations (PSs) and their destinations. Gravity drainage and feasible pumped connections define the candidate network. A multiobjective NSGA-II search maximises (1) the fraction of catchment population served by TPs and (2) the ratio of discounted benefits to discounted costs (B/C). The observed Pareto front represents non-dominated alternatives among evaluated solutions, not proof of global optimality. The compromise is the front point nearest the ideal after within-front objective range normalisation; it is not a stakeholder preference or an engineering recommendation.

## Quick start

Install Miniforge or Conda, then open a terminal in the repository root:

```bash
conda env create -f environment.yml
conda activate operwas
python -m ipykernel install --user --name operwas --display-name "Python (operwas)"
jupyter lab notebooks/Operwas.ipynb
```

Select the `Python (operwas)` kernel and use **Restart Kernel and Run All**. The notebook defaults to reference replay with scenarios A0 and B0: no optimiser or hydraulic simulation runs. Edit `SELECTED_SCENARIOS` to select any nonempty subset of the six scenario IDs, in any display order. To run new optimisations, set `RUN_OPTIMISER=True` and `REPLAY_BUNDLED_REFERENCE_RESULTS=False`. Start with 10 individuals × 10 generations, then increase to 100 × 100 to match the reference budget. The base seed is 20261126, with offsets 0–5 by scenario. Results are stochastic; matching the seed and budget is not a guarantee of byte-identical new optimisation results across dependency versions/platforms.

`environment.yml` specifies Python 3.10 and the scientific dependencies used by the full workflow. A fresh Conda solve has not been independently verified. Reference replay and preflight need NumPy, pandas, NetworkX, Matplotlib, SciPy, openpyxl, rasterio, GeoPandas, Shapely and Jupyter. New optimisation additionally requires `platypus-opt`. Original GIS preprocessing requires GDAL, pygeoprocessing and rtree; SWMM simulation requires PySWMM. No pytest dependency is required.

## Model and scenarios

| Scenario | Planning alternative | Module 3 sewer refinement | Module 4 treatment refinement |
|---|---|---|---|
| A0 | Gravity, variable number of TPs | Off | Off |
| A1 | Gravity, variable number of TPs | On | Off |
| A2 | Gravity, variable number of TPs | On | On |
| B0 | Gravity and feasible pumping | Off | Off |
| B1 | Gravity and feasible pumping | On | Off |
| B2 | Gravity and feasible pumping | On | On |

- **Module 1:** GIS preprocessing of subcatchments, population, reuse area and network-length curves.
- **Module 2:** pumping geometry and feasibility; the synthetic runner uses intermittent pumping cost assumptions and rejects zero-pressure connections.
- **Module 3:** hydraulic-model-informed sewer-cost lookup. Exact stored costs for one, two or three TPs; for more than three TPs, the lookup adds single costs and pair/triple inclusion–exclusion corrections, neglecting higher-order interactions. A0/B0 use the approximate sewer-cost curve instead.
- **Module 4:** optional selection of compatible treatment trains and refined cost estimates using the bundled technology knowledge base. The intended reuse classes are agricultural, urban and no reuse.

The model evaluates candidate assignment, network connectivity (including no directed cycles), pumping feasibility, service and reuse possibilities, and costs/benefits. Onsite sanitation is accounted for where population is not served by TPs. Monetary totals combine wastewater collection, treatment and land, pumping, reclaimed-water and freshwater management, and onsite costs. Economic assumptions are illustrative, not site-calibrated.

## Synthetic study area and required inputs

The example is fictional: a 3 km × 3 km area, 100 × 100 cells at 30 m, 15,000 inhabitants, two natural drainage basins, four tariff zones and nine candidate sites. The natural drainage network serves as a connectivity proxy, not a constructed sewer map. Costs are synthetic currency units (SCU); existing variable names and CSV headers use ILS for compatibility. Onsite construction is 2,550 SCU per unit, emptying 450 SCU per event. The original workbook and explicit case-local override JSON are both retained.

| Input | File format / purpose |
|---|---|
| DEM, flow direction, accumulation, population, land price and reuse classes | Aligned GeoTIFFs |
| Candidate points, grid and stream network | Shapefiles with sidecars; candidate CSV with coordinates and downstream IDs |
| Water use and economics | XLSX workbook, JSON assumptions and onsite override |
| Subcatchments, town population, reuse areas/network lengths | Module 1 CSV tables, radius-dependent curves |
| Pumping geometry | Module 2 NumPy arrays of head and pumped/gravity lengths |
| Refined sewer costs | Module 3 candidate-ID lookup CSV; 129 combinations |
| Treatment technology information | Module 4 JSON knowledge base |

For another area, replace the primary inputs and regenerate the dependent tables and pumping geometry; use consistent projected coordinates and candidate IDs. The present GIS/economic code assumes four town categories. The synthetic scenario runner is intentionally case-specific; adaptation to other cases requires checking configuration, schemas and economics. See [the data dictionary](examples/synthetic_case/README.md).

## Repository structure

```text
README.md
 environment.yml
 run_case.py
 src/
   modules/                  preprocessing, cost and objective models
   planning_options/         NSGA-II alternatives
   utils/                    shared computations and plotting
 notebooks/Operwas.ipynb      single Run-All notebook
 examples/synthetic_case/
   inputs/                   primary GIS and economic data
   config/                   scenario, onsite and workbook settings
   generated_databases/      prepared Modules 1–3 inputs
   reference_results/        six chronological histories and decisions
   tools/                    synthetic input and sewer regeneration utilities
   tests/                    spatial and regeneration checks
 tests/                      regression tests
 outputs/                    ignored, created at runtime
```

All default runtime input paths resolve to `examples/synthetic_case/`; no duplicate installation or copying of datasets is needed.

## Command-line execution and validation

From the repository root, preflight a scenario without running optimisation:

```bash
python run_case.py --scenario A0 --output outputs/preflight/A0 --onsite-json examples/synthetic_case/config/onsite.json
```

A small new run (use a **fresh output path**):

```bash
python run_case.py --scenario A0 --output outputs/smoke/A0 --onsite-json examples/synthetic_case/config/onsite.json --population 10 --generations 10 --seed 20261126 --run
python run_case.py --scenario B0 --output outputs/smoke/B0 --onsite-json examples/synthetic_case/config/onsite.json --population 10 --generations 10 --seed 20261129 --run
```

`--fixed-tps N` enables the optional fixed-number gravity planning mode for an A scenario. The six standard notebook scenarios use variable numbers of TPs. For validation:

```bash
python -m unittest discover -s tests -v
python examples/synthetic_case/tests/validate_case.py --case examples/synthetic_case
```

## Four decision-support outputs

The notebook displays and exports each selected scenario comparison to `outputs/<run>/comparison/` as PNG and PDF with associated CSV tables.

1. **Individual Pareto panels:** all evaluations, distinct non-dominated solutions, a compromise star and optional Huang decentralisation colouring (undefined values shown in grey).
2. **Hypervolume convergence:** cumulative non-dominated archive of all chronological evaluations, reference point (0,0), coverage scaled by 1 and B/C by one common scale across selected scenarios. Use the same explicit scale across batches to compare them; a plateau does not prove convergence.
3. **Combined Pareto fronts and cost composition:** selectable cost donuts and selection markers using actual objective cost components, not alternative diagnostic estimates.
4. **Spatial layouts:** selected TP and PS IDs, natural drainage links and pumped directions, with population background. These are schematic layouts, not detailed sewer designs.

All three solution-selection figures share the same 12-decimal distinct-front selector and earliest-evaluation tie rule. The notebook checks compromise IDs match. Preserve full `results_total_*.csv` and `solutions_*.csv` histories to regenerate convergence and maps. New runs store these alongside run manifests and node records; notebook validation logs and selection tables are also kept under the ignored `outputs/` directory.

## Reproducibility and limitations

The six bundled reference histories contain 10,000 evaluations each (60,000 total), generated with the prepared synthetic databases. Replay reproduces the four decision-support output types without re-running NSGA-II. Module 1 generator execution and Module 3 hydraulic simulations were confirmed by the repository owner; independent GIS regeneration and hydraulic simulation have not been repeated for this release. The complete set of 333 prepared subnetworks and 14 initial SWMM input examples is retained for structural verification and regeneration. The reference lookup is not a substitute for hydraulic design or engineering verification. The supplied synthetic coordinates do not identify actual case-study sites. See the [case README](examples/synthetic_case/README.md) for regeneration procedures, provenance and caveats.

## Rights and citation

No licence has been assigned to this package. The repository owner must confirm software ownership and contributor permissions, third-party source attribution, and permission to redistribute the treatment-technology knowledge base and any externally derived coefficients before public distribution. A licence and formal citation metadata should be added only after that review. The knowledge base is retained here for owner review and reproducibility; its inclusion is not a grant of redistribution rights. Do not publish the package publicly until those questions are resolved.
