# Data

Expected file: `Power_Plant_Data_Set.csv` with columns `AT`, `V`, `AP`, `RH`, `PE`.

The course-supplied CSV (47,844 rows, including repeated header rows and duplicate records) is based on the public **Combined Cycle Power Plant** dataset from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant

The notebook coerces all fields to numeric, drops unparsable rows and removes exact duplicates, so a CSV built from the UCI file with the same five columns will also work.
