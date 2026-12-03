# Data

Expected file: `Smart_Grid_Stability.csv` (60,000 rows: `tau1–tau4`, `p1–p4`, `g1–g4`, `stab`, `stabf`)

Source: **Smart Grid Stability (augmented)** on Kaggle, P. Breviglieri:
https://www.kaggle.com/datasets/pcbreviglieri/smart-grid-stability

This is an augmented version of the original 10,000-sample UCI *Electrical Grid Stability Simulated Data* (V. Arzamasov et al., 2018), with the three consumer nodes permuted to create six copies of each simulation. The notebook drops the `stabf` label column.
