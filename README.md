# Reproducible Research Package - Full Paper Version

## Paper Title
A hybrid conjugate gradient method with alpha-cut for solving large-scale asymmetric fuzzy linear systems

## Author
N. Hassasi

## Final Configuration (As per paper)
| Parameter | Value |
|-----------|-------|
| Matrix dimension (n) | 1000 x 1000 |
| Alpha levels | 11 (0.0 to 1.0) |
| Independent trials | 30 |
| Stopping criterion | 1e-6 |
| Random seed | 42 |
| Weight function | phi(alpha) = alpha^2 |

## Output Files

### Figures
- figures/Figure_1.png - Weight function optimization + spectral analysis (4 subplots)
- figures/Figure_2.png - Output uncertainty + sensitivity analysis (2 subplots)

### Tables
- tables/table1_triangular.csv - Example 1 results (Table 1 in paper)
- tables/table2_trapezoidal.csv - Example 2 results (Table 2 in paper)
- tables/table4_robotic.csv - Example 3 results (Table 4 in paper)

### Raw Data
- data_raw/example1_triangular_raw.json
- data_raw/example2_trapezoidal_raw.json
- data_raw/example3_robotic_raw.json

## Reproduction Instructions

1. Install dependencies: pip install -r requirements.txt
2. Run the script: python reproduce_final.py
3. Results will be in the paper_results_1000x1000/ folder

## Reproducibility Guarantee
All results are fully reproducible with the same random seed (42).

---
Generated: 2026-06-09 22:52:44