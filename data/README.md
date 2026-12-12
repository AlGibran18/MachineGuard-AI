# Dataset acquisition and handling

## Selected dataset

**AI4I 2020 Predictive Maintenance Dataset**

Official source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset is a synthetic predictive-maintenance benchmark published through the UCI Machine Learning Repository. The original CSV contains 10,000 observations and 14 columns.

## Download instructions

1. Open the official UCI dataset page above.
2. Use the **Download** option on that page to get the original ZIP archive.
3. Extract `ai4i2020.csv` from the archive.
4. Place the original CSV in this folder using the filename:

   `data/raw/ai4i2020.csv`

5. Do not edit the raw file. Cleaning and transformations should produce separate files under `data/processed/`.

The CSV acquired for the initial validation has SHA-256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`. The [data understanding notebook](../notebooks/01_data_understanding.ipynb) prints the hash for each run.

## Folder policy

- `data/raw/`: original downloaded source data; keep it unchanged.
- `data/processed/`: generated datasets after validation or preprocessing.
- Raw and processed data files are excluded from ordinary Git commits. Data versioning will be introduced with DVC so the repository can record data versions without repeatedly committing generated data files.

The `.gitkeep` files only preserve the empty folder structure; they are not datasets.

## License and attribution

The UCI dataset page lists the dataset under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. Review the source page before redistributing the data.

Suggested attribution:

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C

## Expected validation

After downloading, run all cells in the notebook to verify:

- The file can be read successfully.
- Expected columns and row count are present.
- Data types are appropriate.
- Missing values and duplicate rows are checked.
- The target distribution of `Machine failure` is measured.
- Identifier and target columns are separated from candidate input features.

Do not assume that the downloaded file is valid solely because the source page reports its metadata; run the checks locally and record the actual results.

## Initial validation results

The CSV identified by the hash above has 10,000 rows and 14 columns, with no missing values, duplicate full rows, or duplicate rows after excluding the identifier columns.

| `Machine failure` | Rows | Share |
| --- | ---: | ---: |
| 0 | 9,661 | 96.61% |
| 1 | 339 | 3.39% |

The recorded target and the failure-mode flags disagree in 27 rows. Eighteen rows have a failure-mode flag but a target of `0`, and nine have a target of `1` with all five flags unset. Use the recorded `Machine failure` column as the primary target and keep the flags outside the classifier inputs.
