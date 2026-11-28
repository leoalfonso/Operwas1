# Synthetic case: data and provenance

The fictional study area uses a 100 × 100 grid at 30 m resolution, synthetic projected EPSG:32636 coordinates, 15,000 inhabitants, nine candidate sites and two corner outlets. The DEM combines elevation potentials toward the NW and SE outlets, seeded smooth undulations and incised valleys; priority filling and D8 routing define the natural drainage divide. Four Gaussian settlement components provide the population distribution. The spatial generation seed is 20261121, with a stream threshold of 38 cells. The geography is not a real location.

## Data dictionary

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for field-level information. The `inputs/` folder is the sole primary input location, `config/` contains the scenario definitions and explicit onsite overrides, and `generated_databases/` contains the runtime databases. Monetary amounts are SCU, even where internal labels use ILS. `reference_results/` contains six complete chronological histories and matching decision rows. SHA-256 checksums in `data_checksums.json` identify the frozen scientific data. The reference manifest records individual scenario seeds and the original sewer lookup hash.

## Provenance and limitations

The owner confirmed executing the original four Module 1 generators. All 41 active data files matched the data used in the reference optimisation; independent regeneration logs were not supplied. `generated_databases/module_1/PROVENANCE.json` records hashes and provenance. Pumping matrices describe head and pumped/gravity lengths for all candidate pairs. The synthetic runner uses strict zero-pressure rejection, intermittent pumping economics, 5% annual station maintenance, 30% station replacement in year 10, and unit capital-cost factors. These are illustrative assumptions.

The supplied Module 3 lookup contains 9 singles, 36 pairs and 84 triples (129 combinations); the original outlet-ID table and mapping are retained. The owner confirmed hydraulic simulation. The distributed prepared GIS subnetworks (333 folders) and 14 initial INP models support structural tests and rebuilding models; they are not the complete final simulation outputs. A representative set of 18 final models was structurally inspected during case preparation; no full set of hydraulic reports or binary outputs is available. The final representative models were identical to the corresponding initial models, consistent with no diameter change but not proof of convergence. Candidate 2 (outlet 3551) has a degenerate zero-length collection network (one outfall, no pipes) and a 1,500 SCU manhole charge. The sewer cost estimate for more than three TPs uses single costs, pair corrections and triple corrections; no higher-order hydraulic model is solved during optimisation. SWMM inflows are based on nearest-manhole population allocation, 200 m search radius, 100 L/person/day, 0.5% annual growth and 20-year design horizon. These are distinct from the workbook average-flow assumptions. Separate subnetworks do not globally enforce unique population allocation across models.

The treatment technology knowledge base is unchanged generic reference data, not a locally calibrated SCU technology dataset. Redistribution permission and source attribution require owner confirmation. The package does not independently establish hydraulic adequacy or global optimisation convergence.

## Regeneration (optional)

Normal replay or optimisation uses the prepared inputs directly. Do not overwrite them when regenerating. Work in a separate checkout for Module 1/2, because the generators write to configured database paths. From the root with the full Conda environment:

```bash
python -m src.modules.module_1_data_generator.subcatchments
python -m src.modules.module_1_data_generator.pop_per_town
python -m src.modules.module_1_data_generator.reuse_area
python -m src.modules.module_1_data_generator.reuse_network
python -m src.modules.module_2_feasible_pumping.pumping
```

Compare regenerated CSVs with the frozen reference using `python examples/synthetic_case/tests/verify_module1_regeneration.py <fresh-module-1-folder> --baseline <original-module-1-folder>`. Do not replace validated data based solely on a successful command.

To regenerate primary synthetic inputs in a different folder (not required for the frozen case):

```bash
python examples/synthetic_case/tools/generate_spatial.py --output outputs/regenerated_case
python examples/synthetic_case/tools/generate_user_inputs.py --output outputs/regenerated_case/inputs/operwas_user_input_synthetic.xlsx
```

The workbook generator creates the base workbook; the case-local onsite override in `config/onsite.json` is applied at runtime. Regeneration may differ at the file-byte level depending on library versions.

To regenerate the synthetic sewer database using the original GIS extraction, INP writer, PySWMM resizing and cost functions in a separate output directory:

```bash
python examples/synthetic_case/tools/generate_sewer_database.py --output outputs/regenerated_sewers --hydraulics --costs
```

This expensive optional workflow has not been independently executed during packaging. The synthetic price table is defined in that driver. Inspect hydraulic results and validate all 129 cost combinations before using a new lookup with `run_case.py --sewer-db <path>`. To reuse the bundled 333 prepared subnetworks instead of repeating GIS extraction, add `--prepared` to the regeneration command; the driver copies only the selected combination sizes to the new output folder. For detailed inspection, `python -m src.modules.module_3_pipe_network_design.network_plotting_final <subnetwork-or-combination-folder> --output outputs/sewer_map.png` plots geometry and available INP diameters. Initial INP diameters must not be interpreted as verified final diameters. Do not substitute costs from unsimulated initial models.
