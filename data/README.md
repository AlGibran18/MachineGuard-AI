# Dataset acquisition and handling

## Selected dataset

**AI4I 2020 Predictive Maintenance Dataset**

Official source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset is a synthetic predictive-maintenance benchmark published through the UCI Machine Learning Repository. The original CSV contains 10,000 observations and 14 columns.

## Download instructions

1. Open the official UCI dataset page above.
2. Use the **Download** option on that page.
3. Extract the downloaded archive if necessary.
4. Place the original CSV in this folder using the filename:

   `data/raw/ai4i2020.csv`

5. Do not edit the raw file. Cleaning and transformations should produce separate files under `data/processed/`.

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

After downloading, the data-understanding milestone should verify:

- The file can be read successfully.
- Expected columns and row count are present.
- Data types are appropriate.
- Missing values and duplicate rows are checked.
- The target distribution of `Machine failure` is measured.
- Identifier and target columns are separated from candidate input features.

Do not assume that the downloaded file is valid solely because the source page reports its metadata; run the checks locally and record the actual results.
