# AI4I preprocessing

The primary classifier uses the recorded `Machine failure` target. The feature allowlist contains product `Type` and the five operating measurements in the [data dictionary](DATA_DICTIONARY.md). Identifiers and failure-mode flags stay outside the model inputs.

`split_dataset` makes a reproducible 70% training, 15% validation, and 15% test split with seed `42` by default. Both split steps are stratified by the target. The output retains the original row index so each observation can be traced back to the CSV.

`build_preprocessor` returns an unfitted scikit-learn `ColumnTransformer`. It one-hot encodes `Type` and standardizes the five numeric inputs. Fit it on training rows and reuse the fitted transformer for validation and test rows. An unseen type produces zeros in the one-hot columns. In the modeling phase, put this transformer inside the estimator pipeline so cross-validation fits it separately on each training fold.

## Reproduce the data check

Follow the [dataset download instructions](../data/README.md) and use the project environment with `requirements.txt` installed. From the repository root, run `python -m pytest -q` to check the preprocessing code. To verify the split and transformations on the original CSV, run the following in a Python session from the same directory.

```python
import pandas as pd

from src.preprocessing import build_preprocessor, split_dataset

data = pd.read_csv("data/raw/ai4i2020.csv")
splits = split_dataset(data)
preprocessor = build_preprocessor().fit(splits.train.X)

for name, partition in (
    ("Train", splits.train),
    ("Validation", splits.validation),
    ("Test", splits.test),
):
    transformed = preprocessor.transform(partition.X)
    print(name, transformed.shape, int(partition.y.sum()), f"{partition.y.mean():.2%}")

print(preprocessor.get_feature_names_out().tolist())
```

The validated AI4I CSV produces eight transformed features. All 10,000 row indices occur once across the three partitions.

| Partition | Rows | Recorded failures | Failure share |
| --- | ---: | ---: | ---: |
| Training | 7,000 | 237 | 3.39% |
| Validation | 1,500 | 51 | 3.40% |
| Test | 1,500 | 51 | 3.40% |
