# Dataset acquisition and handling

## Selected dataset

**AI4I 2020 Predictive Maintenance Dataset**

Official source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset is a synthetic predictive-maintenance benchmark published through the UCI Machine Learning Repository. The original CSV contains 10,000 observations and 14 columns.

## Restore the original CSV

From the repository root, use `python -m src.data.restore_ai4i` to download the official ZIP, extract `ai4i2020.csv`, and verify its SHA-256 before writing `data/raw/ai4i2020.csv`. Use `--archive /path/to/uci.zip` for an archive you already downloaded. The command checks an existing CSV and preserves it if its contents differ.

To download it manually, follow the steps below and run `python -m src.data.restore_ai4i` afterward to verify the file.

1. Open the official UCI dataset page above.
2. Use the **Download** option on that page to get the original ZIP archive.
3. Extract `ai4i2020.csv` from the archive.
4. Place the original CSV in this folder using the filename:

   `data/raw/ai4i2020.csv`

5. Do not edit the raw file. Cleaning and transformations should produce separate files under `data/processed/`.

The benchmark CSV has SHA-256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`. The [data understanding notebook](../notebooks/01_data_understanding.ipynb) prints the hash for each run.

## DVC versioning

Git tracks [the DVC pointer](raw/ai4i2020.csv.dvc), which records MD5 `f0adaa9c5e25366c6df1cc2684479871` and the size of 522,048 bytes. Each checkout can populate its local DVC cache from the official UCI archive without credentials. A shared DVC remote can be configured separately when there is a shared storage destination.

From a clean checkout in Codespaces, set up the optional DVC environment and seed the cache.

```bash
python -m venv .venv-dvc
source .venv-dvc/bin/activate
python -m pip install -r requirements-dvc.txt
python -m src.data.restore_ai4i
dvc commit data/raw/ai4i2020.csv.dvc
dvc status data/raw/ai4i2020.csv.dvc
```

On Windows PowerShell, activate the environment with `.\.venv-dvc\Scripts\Activate.ps1`. If DVC reports a site-cache permission error, set `$env:DVC_SITE_CACHE_DIR = Join-Path $PWD '.dvc/tmp/site-cache'` before running DVC. The restore command verifies the benchmark bytes before the commit command adds them to the local cache. A successful seed leaves the Git-tracked pointer unchanged. Run `deactivate` before returning to the benchmark environment.

When the object is already in the DVC cache and the workspace file is missing, restore it with `dvc checkout data/raw/ai4i2020.csv.dvc`. Run `python -m src.data.restore_ai4i` to confirm the restored file's SHA-256.

## Folder policy

- `data/raw/`: original downloaded source data; keep it unchanged.
- `data/processed/`: generated datasets after validation or preprocessing.
- Git excludes raw and processed data bytes. The DVC pointer records the original CSV version, and the local DVC cache stores the object.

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
