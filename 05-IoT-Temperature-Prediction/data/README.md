# Data

Expected file: `IoT_Telemetry_Sensor_Data.xlsx` with columns `ts`, `device`, `co`, `humidity`, `light`, `lpg`, `motion`, `smoke`, `temp` (405,184 rows).

Source: **Environmental Sensor Telemetry Data** on Kaggle, G. Stafford:
https://www.kaggle.com/datasets/garystafford/environmental-sensor-data-132k

Kaggle provides the data as a CSV. Either save it as `.xlsx` with the name above, or change `DATA_PATH` in the notebook to the CSV file and replace `pd.read_excel` with `pd.read_csv`.
