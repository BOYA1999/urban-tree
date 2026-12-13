# Urban tree cover reporting across 40 urban centres

Python code for *How reporting units change urban tree cover indicators across 40 urban centres*. The main comparison keeps the residential population, mapped tree cover, study domain and approximately 300 m neighbourhood fixed while changing how values are assigned at 100 m and nominal 1 km² reporting supports.

## Environment

Use Python 3.12 and install the pinned dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

Run the remaining commands from the repository root. The repository's MIT licence covers the code. Each source dataset retains its provider's terms.

## Choose a reproduction path

This repository contains code and instructions. Obtain spatial inputs from the providers below. The study's derived CSVs are distributed separately in the supplementary files. Run the commands from the repository root. The scripts write to local results folders.

### Rebuild the analysis from spatial data

Starting from the source maps, run the [global](#global-analysis) and [local](#local-canopy-comparisons) preparation steps below. Then follow [reporting rules and map releases](#reporting-rules-and-map-releases). If you already have all the aligned inputs, the following command runs the analysis in order, including the new comparisons.

```sh
python -u -X utf8 reproduce.py
python -X utf8 summarize_reporting.py
```

The full run needs 130 files in the following locations. The roster and 129 arrays must use the same 40 centre IDs and grid alignment.

| Location | Files |
| --- | --- |
| `data/` | `centre_sample.csv` |
| `data/worldcover/`, `data/impact/`, `data/worldcover2021/` | One `<id>.npz` per centre per product or release |
| `revision_20261120/data/` | `nyc2017.npz`, `nyc2021.npz`, `toronto2018.npz` |
| `revision_external_20261120/data/` | `london2020_22.npz`, `paris2021.npz`, `melbourne2021.npz`, `saopaulo2017.npz` |
| `revision_review_20261120/data/` | `melbourne2022_catchments.npz`, `saopaulo2017_municipal.npz` |

### Check against supplementary tables

With the same aligned inputs, optionally supply the path to an extracted copy of `Supplementary_Data.zip`. It must contain `Results/` and `Original_analyses/`. Keep the reference folder separate from the generated files.

```sh
python -u -X utf8 reproduce.py ../Supplementary_Data
```

The runner checks all 28 regenerated tables in their original row and column order. The absolute and relative numerical tolerances are both 1e-9. Without a reference folder it checks that the outputs exist. The WorldPop comparison and two provider checks require additional source files and separate commands below. The historical New York overview check is an archived observation.

### Summarise existing tables without spatial inputs

With Python and pandas, pass the folder containing `block_rules.csv`, `crossed_cutoffs.csv` and `worldcover_releases.csv`. Without an argument, the script uses the locally generated `revision_response_20261120/results/` folder.

```sh
python -X utf8 summarize_reporting.py ../Supplementary_Data/Results
```

This check recalculates the paired reductions, region omissions, local comparisons, changes across grid origins and matched release summaries from existing tables. It does not rebuild the spatial fields.

## Global analysis

The two preparation commands reconstruct the 40-centre selection and align the public 2020 inputs on the 100 m GHS Mollweide grid. They require network access and several gigabytes of temporary storage. For the 2020 global analysis from existing aligned inputs, place `centre_sample.csv`, `worldcover/<id>.npz` and `impact/<id>.npz` under `data/` and start with `code/analysis.py`.

```sh
python -X utf8 code/prepare.py worldcover
python -X utf8 code/prepare.py impact
python -X utf8 code/analysis.py
python -X utf8 code/summarize.py
python -X utf8 revision_20261120/code/neighbourhood.py
python -X utf8 revision_response_20261120/code/followup.py --global-only
```

- `results/` contains the same-cell comparisons at all report widths, grid-origin sensitivity and summary tables.
- `revision_20261120/results/` contains the fixed-neighbourhood results for the same-cell, 300 m and 500 m definitions. The 300 m check evaluates all 100 nominal 1 km grid origins.
- `revision_response_20261120/results/` contains fixed and relative threshold diagnostics, geometry and eligibility checks, local metric grid results and paired bootstrap summaries.

The exploratory population check uses the six region-leading footprints in `data/centres.gpkg` and streams or reuses the six WorldPop clips. The independent source check reads the original tree-cover tiles.

```sh
python -X utf8 code/population_sensitivity.py
python -X utf8 code/verify.py
```

Global sources are the European Commission Joint Research Centre's [GHS Urban Centre Database R2024A v1.2](https://doi.org/10.2905/1A338BE6-7EAF-480C-9664-3A8ADE88CBCD), [GHS-SMOD R2023A](https://doi.org/10.2905/A0DF7A6F-49DE-46EA-9BDE-563437A6E2BA) and [GHS-POP R2023A](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE), together with [UN M49](https://unstats.un.org/unsd/methodology/m49/overview/), [ESA WorldCover 2020 v100](https://doi.org/10.5281/zenodo.5571936), [Impact Observatory, Microsoft and Esri 2020 land cover](https://registry.opendata.aws/io-lulc/) and [WorldPop Global2 R2025A v1](https://doi.org/10.5258/SOTON/WP00839).

## Local canopy comparisons

Start with the global arrays and fixed-neighbourhood baseline above. Create `revision_20261120/data/cache/`. Save the NYC 2017 COG as `revision_20261120/data/cache/nyc-land-cover-2017.tif` and extract the Toronto geodatabase to `revision_20261120/data/cache/LandCover2018.gdb`. The NYC 2021 command reads the Zenodo raster by windows. [NYC 2017 catalogue and COG](https://source.coop/betanyc/nyc-land-cover-2017) · [Toronto geodatabase download](https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/61642048-56bb-4050-b7c3-f569fcf94527/resource/69419e11-2dfa-4bcc-bed0-43a9dd2d0973/download/landcover2018_gdb.zip) · [NYC 2021 data](https://doi.org/10.5281/zenodo.14053441)

```sh
python -X utf8 revision_20261120/code/local_reference.py nyc2017
python -X utf8 revision_20261120/code/local_reference.py nyc2021
python -X utf8 revision_20261120/code/local_reference.py toronto2018
python -X utf8 revision_20261120/code/local_reference.py

python -X utf8 revision_external_20261120/code/fetch_reference_sources.py
python -X utf8 revision_external_20261120/code/prepare_external.py london2020_22
python -X utf8 revision_external_20261120/code/prepare_external.py paris2021
python -X utf8 revision_external_20261120/code/prepare_external.py melbourne2021
python -X utf8 revision_external_20261120/code/prepare_external.py saopaulo2017
python -X utf8 revision_external_20261120/code/compare_external.py

python -X utf8 revision_review_20261120/code/expand_melbourne.py
python -X utf8 revision_review_20261120/code/expand_saopaulo.py
python -X utf8 revision_review_20261120/code/review_analysis.py
python -X utf8 revision_response_20261120/code/followup.py
```

The local sequence produces matched-domain comparisons for six centres, the Melbourne and São Paulo footprint extensions, London and Paris threshold diagnostics, and tables of agreement between maps. The expanded source files and the municipal rasters require substantial disk space. The provider inputs, survey vintages, coverage and licences are documented in the [local source manifest](revision_external_20261120/source_manifest.md).

The aligned arrays use row and column offsets from `(-18,041,000, 9,000,000)` in ESRI:54009. Global arrays store land, tree and valid 10 m pixel counts, estimated residential population and the 2020 core flag. Local arrays use 2 m sampling of polygons or rasters and the same 100 m grid. Signed changes in canopy or attainment are in percentage points. Gross switching is a share of residents.

## Reporting rules and map releases

After preparing the 2020 global arrays, run the 2021 preparation once. It uses the 2020 WorldCover grid and source tile list for each centre, reads [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) by window and writes 100 m counts under `data/worldcover2021/`. Existing arrays are skipped, so a paused download can resume. For a fresh rebuild start with an empty output directory.

```sh
python -X utf8 code/prepare_worldcover2021.py
```

With the global and local arrays ready, run the following commands to regenerate the reporting comparisons alone. The final command measures the north–south span of each projected block along a meridian and needs `geometry.csv` from `followup.py`. The full `reproduce.py` run includes all three analysis commands.

```sh
python -X utf8 revision_response_20261120/code/reporting_rules.py
python -X utf8 revision_response_20261120/code/compare_releases.py
python -X utf8 code/measure_meridional_spans.py revision_response_20261120/results/geometry.csv revision_response_20261120/results/geometry_meridional_spans.csv
```

All five tables are written to `revision_response_20261120/results/`.

| Table | Contents |
| --- | --- |
| `block_rules.csv` | Gross switching and net attainment under area-weighted means, resident-weighted means and a majority label. The fixed 300 m field is evaluated at 25%, 30% and 35% at the standard origin and at 30% across 100 grid origins. |
| `rule_summary.csv` | Equal-centre medians and paired reductions. The intervals use 10,000 bootstrap draws within regions and seed 20261213. |
| `crossed_cutoffs.csv` | London and Paris under a 30% cut-off and three map-specific percentiles. Percentiles are estimated on residents with positive cover in all three maps and held fixed when evaluating both populations. |
| `worldcover_releases.csv` | The 2020 and 2021 WorldCover releases on a common footprint with fixed 2020 boundaries and population. |
| `geometry_meridional_spans.csv` | Latitude limits and geodesic meridional distances in metres for the 40 centres. |

Gross switching counts residents who cross the threshold in either direction, as a percentage of the evaluated population. Net change is block attainment minus fine-grid attainment in percentage points. Exact ties attain. The majority label minimises switching when each resident carries equal cost. The joint count records centres where resident weighting reduces switching but increases the absolute net change.

The releases differ in classification algorithm and year. This comparison tests whether reporting effects recur across releases. It cannot identify canopy growth or loss. See the [ESA release notes](https://esa-worldcover.org/en/data-access). Attribution for derived 2021 counts follows [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
