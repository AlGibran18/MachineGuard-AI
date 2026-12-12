# AI4I 2020 — Data Dictionary

## Dataset overview

The initial MachineGuard AI benchmark is the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository.

UCI describes it as a synthetic dataset reflecting predictive-maintenance data encountered in industry. The original CSV contains 10,000 observations and 14 columns. UCI reports no missing values; this must still be checked during project data validation.

Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Column reference

| Column | Role in original data | Meaning | Unit / values |
|---|---|---|---|
| `UDI` | Identifier | Unique data-point identifier | Integer |
| `Product ID` | Identifier | Product identifier | Categorical identifier |
| `Type` | Candidate input | Product quality/type variant | `L`, `M`, `H` |
| `Air temperature [K]` | Candidate input | Ambient air temperature | Kelvin (K) |
| `Process temperature [K]` | Candidate input | Process temperature | Kelvin (K) |
| `Rotational speed [rpm]` | Candidate input | Machine rotational speed | Revolutions per minute (rpm) |
| `Torque [Nm]` | Candidate input | Machine torque | Newton-metre (Nm) |
| `Tool wear [min]` | Candidate input | Accumulated tool wear | Minutes (min) |
| `Machine failure` | Primary target | Whether a machine failure is recorded | Binary: 0 or 1 |
| `TWF` | Failure-mode target | Tool Wear Failure | Binary: 0 or 1 |
| `HDF` | Failure-mode target | Heat Dissipation Failure | Binary: 0 or 1 |
| `PWF` | Failure-mode target | Power Failure | Binary: 0 or 1 |
| `OSF` | Failure-mode target | Overstrain Failure | Binary: 0 or 1 |
| `RNF` | Failure-mode target | Random Failure | Binary: 0 or 1 |

## Initial modeling decision

For the first supervised task:

- **Target (`y`):** `Machine failure`.
- **Candidate inputs (`X`):** `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`.
- **Exclude identifiers:** `UDI` and `Product ID` are identifiers and will not be used as predictive inputs by default.
- **Exclude other target labels from inputs:** `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are labels describing failure modes. Using them to predict `Machine failure` would introduce target leakage.

The five failure-mode columns may be analyzed separately in a later experiment, but they must remain outside the input features for the primary binary classifier.

## Important interpretation notes

1. This is synthetic benchmark data, not direct evidence from a deployed factory.
2. The dataset supports a failure-classification experiment. It does not provide an explicit Remaining Useful Life (RUL) target or a complete run-to-failure sequence.
3. An anomaly is not automatically a machine failure. Anomaly-detection results must be interpreted separately from the supervised failure label.
4. Validate column names, data types, missing values, duplicates, target distribution, and value ranges after downloading the CSV.

## Reference

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5HS5C

Dataset license: CC BY 4.0. See the UCI dataset page for the license terms and attribution requirements.
