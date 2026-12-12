# Replication files: Local Whitening: Inference under Spatial Unit Roots and Smooth Confounding

Public repository: https://github.com/tuanp83/local-whitening-replication

Python 3.9 or later with numpy and scipy, and matplotlib for `fig_power.py` (versions used: `requirements.txt`). All random seeds are fixed. The folders `results/` and `tables/` hold the output; create them if they do not exist. Run every script from the folder `code/` and redirect its output to the file in `results/` named in the table, then run `make_tables.py`. Only `geo_water.py` and `geo_path.py`, whose output is included in `data/`, also need geopandas and shapely 2.

| Output | Script |
|---|---|
| `results/mc17_cz.txt`, `mc17_lattice.txt`, `mc17_uniform.txt` and the `.npz` files of the same names (default procedure, Tables 2 and S.13, Figure 1, Section 5.2) | `mc17_default.py cz 2000`, `mc17_default.py "lattice 1024" 2000`, `mc17_default.py "uniform 2025" 2000` |
| `tables/fig_power.pdf` (Figure 1) | `fig_power.py`, after `mc17_default.py` |
| `results/mc1_cz.txt`, `mc1_lattice.txt`, `mc1_uniform.txt` (GLS for the six error laws in Table 2, Table S.11) | `mc1_main.py cz`, `mc1_main.py "lattice 1024"`, `mc1_main.py "uniform 2025"` |
| `results/mc14_*.txt` (confounders constructed against the test, Table 3) | `mc14_adverse.py 16 4000`, `mc14_adverse.py 32 4000`, `mc14_adverse.py 48 4000`, `mc14_adverse.py 64 2000` |
| `results/mc6_*.txt` (GLS with polynomials, waves, Table 4) | `mc6_gls_poly.py cz 500`, `mc6_gls_poly.py "lattice 1024" 500`, `mc6_gls_poly.py "uniform 2025" 500` |
| `results/mc6b_*.txt` (hills and ridges, Table 4) | the same commands with the additional argument `other` |
| `results/mc18_*.txt` (GLS with tensor-product B-splines, Table 4 and Section 5.6) | `mc18_gls_spline.py cz 500`, `mc18_gls_spline.py "lattice 1024" 500`, `mc18_gls_spline.py "uniform 2025" 500` |
| `results/mc7_*.txt` (local whitening and choice of the order, Tables 4 and S.5) | `mc7_order.py cz 2000`, `mc7_order.py "lattice 1024" 2000`, `mc7_order.py "uniform 2025" 2000` |
| counts quoted in Sections 5.6 and S.4 | `mc7_summary.py` |
| `results/mc2_rate.txt` (Table S.12) | `mc2_rate.py` |
| `results/mc3.txt` (Table S.10; the variance of the t statistic quoted in Section 4.2 is from `mc9_fd.txt`, with more replications) | `mc3_first_diff.py` |
| `results/mc9_fd.txt` (variance of the t statistic in Section 4.2) | `mc9_fd.py` |
| `results/mc12_regimes.txt` (order zero without a confounder, Section 4.2) | `mc12_regimes.py` |
| `results/mc8_*.txt` (Table S.1) | `mc8_extensions.py cz 2000 1000`, `mc8_extensions.py "lattice 1024" 2000 1000`, `mc8_extensions.py "uniform 2025" 2000 1000` |
| `results/mc10_*.txt` (joint critical values, Section S.4) | `mc10_rule.py cz 2000`, and the same for `"lattice 1024"` and `"uniform 2025"` |
| `results/mc11_*.txt` (further error laws and the sign-change test, Table S.2) | `mc11_designs.py cz 2000`, `mc11_designs.py "lattice 1024" 2000`, `mc11_designs.py "uniform 2025" 1000` |
| `results/mc13_blocks_*.txt` (number of blocks, Table S.3) | `mc13_blocks.py cz 2000`, and the same for `"lattice 1024"` and `"uniform 2025"` |
| `results/mc13own_blocks_*.txt` (the same for the regression on x alone, Table S.3) | the same commands with the additional argument `own` |
| `results/mc15_*.txt` (regression on x alone, Table S.4) | `mc15_own.py cz 2000`, and the same for `"lattice 1024"` and `"uniform 2025"` |
| `results/mc4_efficiency.txt` (efficiency relative to GLS, Section 5.2) | `mc4_efficiency.py` |
| `results/eff_formula.txt` (standard deviation relative to GLS by order and number of predecessors, Section 5.2) | `eff_formula.py` |
| `results/mc5_radius.txt` (radius of the neighbourhood) | `mc5_radius.py` |
| `results/bias_conditional.txt` (bias given the regressor, Section 5.3) | `bias_conditional.py` |
| `results/bias_rate_theta.txt` (rates of the bias of the neighbour coefficient, Section 5.3) | `bias_rate_theta.py` |
| `results/bias_rate.txt` (relative bias of the regression on x alone by sample size in two and three dimensions, Section 5.3) | `bias_rate.py` |
| `results/mc16_order_growing.txt` (choice of the order for a confounder that grows with n, Section 4.3) | `mc16_order_growing.py` |
| `results/app_tailap_MW.txt` (check against published GLS intervals) | `app_tailap_MW.py` |
| `results/app1.txt` (OLS and GLS in Tables 5 and S.6) | `app1_mobility.py` |
| `results/app6_order3.txt` (local whitening with orders 3, 4, the default, in Tables 5 and S.6) | `app6_order3.py` |
| `results/app4_order.txt` (local whitening with orders 2, 3, 4 in Tables 5 and S.6, GLS with polynomials in Section 6) | `app4_order.py` |
| `results/app10_checks.txt` (Assumption 5 at the commuting zones, the rule with all sites, directions and averages over directions, Sections 4.3, 6 and S.5) | `app10_checks.py` |
| `results/app5_extensions34.txt` (averages over directions, C-SCPC after filtering, measurement error with the default orders, Sections 6 and S.5, Table S.8) | `ORDERS=34 python app5_extensions.py` |
| `results/app7_homogeneity34.txt` (equality of the coefficients across blocks and pooled estimates, default orders, Sections 6 and S.5) | `ORDERS=34 python app7_homogeneity.py` |
| `results/app8_water34.txt` (predecessors not separated by open water, default orders, Section S.5) | `ORDERS=34 python app8_water.py`, with `data/water_km.npy` from `geo_water.py` |
| `results/app9_path34.txt` (predecessors by the shortest path over land, default orders, Sections 6 and S.5) | `ORDERS=34 python app9_path.py`, with `data/path_ratio.npy` from `geo_path.py` |
| `results/app5_extensions.txt`, `app7_homogeneity.txt`, `app8_water.txt`, `app9_path.txt` (the same with orders 2, 3, 4, Section S.5) | the same scripts without `ORDERS=34` |
| `results/app2_sensitivity.txt`, `app3_detail.txt` (Sections 6 and S.5, Table S.7) | `app2_sensitivity.py`, `app3_detail.py` |
| `tables/*.tex` | `make_tables.py` |

`lw.py` contains the filter and the block t test, `order.py` the rule for the order (with `full=True` the denominator uses all sites), `cscpc.py` the C-SCPC test, `designs.py` the site designs and error laws, `mwfield.py` the unit root field driven by an exponential field.

Data: `data/` contains files copied unchanged from the replication files of Mueller and Watson (2024), Zenodo, doi:10.5281/zenodo.11199509, CC-BY 4.0. See `data/README.txt`. The files `data/water_km.npy` and `data/path_ratio.npy` are derived from the Natural Earth 1:10m layers land and lakes (public domain), https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip and https://naciscdn.org/naturalearth/10m/physical/ne_10m_lakes.zip.
