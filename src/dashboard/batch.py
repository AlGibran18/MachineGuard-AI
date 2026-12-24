"""Read operating observations from a CSV file and present their batch results."""

import csv
import io
import re
from dataclasses import dataclass, field

import pandas as pd
from pydantic import ValidationError

from src.api.schemas import MAX_BATCH_ROWS, BatchObservation, BatchResponse, FeatureContribution
from src.dashboard.client import FIELD_LABELS
from src.dashboard.explanation import describe
from src.features.schema import FEATURE_COLUMNS


MAX_FILE_MB = 1
MACHINE = "machine_id"
FIELDS = tuple(FIELD_LABELS)
INTEGERS = ("rotational_speed_rpm", "tool_wear_min")
# Both the API field names and the original AI4I column names are accepted.
COLUMN_NAMES = {name.lower(): name for name in (*FIELDS, MACHINE)} | {
    column.lower(): name for column, name in zip(FEATURE_COLUMNS, FIELDS, strict=True)
}
EXPECTED = {
    "machine_type": "must be L, M, or H", "air_temperature_k": "must be a number above 0",
    "process_temperature_k": "must be a number above 0", "rotational_speed_rpm": "must be a whole number above 0",
    "torque_nm": "must be a number of 0 or more", "tool_wear_min": "must be a whole number of 0 or more",
    MACHINE: "must start with a letter or number and have at most 40 letters, numbers, spaces, dots, hyphens, or underscores",
}
LABELS = {**FIELD_LABELS, MACHINE: "Machine"}
SAMPLE = """machine_id,machine_type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min
Press-01,L,298.1,308.6,1551,42.8,0
Press-02,M,303.4,311.7,1353,44.1,192
Mill-01,L,300.0,310.0,1400,58.0,220
Mill-02,H,298.5,309.0,2800,5.0,20
"""


class BatchFileError(ValueError):
    """A problem that prevents the whole file from being read."""


@dataclass(frozen=True)
class BatchFile:
    rows: list[int] = field(default_factory=list)
    observations: list[BatchObservation] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)


def read_header(cells: list[str]) -> dict[int, str]:
    """Map column positions to API fields and require every reading exactly once."""
    columns = {index: COLUMN_NAMES[name] for index, cell in enumerate(cells) if (name := cell.strip().lower()) in COLUMN_NAMES}
    names = list(columns.values())
    if missing := [name for name in FIELDS if name not in names]:
        raise BatchFileError(f"The file has no column for {', '.join(missing)}. Download the sample file to see the format.")
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise BatchFileError(f"The file has more than one column for {', '.join(repeated)}.")
    return columns


def convert(name: str, text: str, decimal_comma: bool) -> str | float | int | None:
    """Convert one cell. Text that is not a plain number stays text, so validation rejects it."""
    text = text.strip()
    if name == MACHINE:
        return text or None
    if name == "machine_type":
        return text.upper()
    number = text.replace(",", ".") if decimal_comma else text
    if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", number, re.ASCII):
        return text
    value = float(number)
    # Spreadsheets and pandas can write whole numbers as 1551.0.
    return int(value) if name in INTEGERS and value.is_integer() else value


def parse_csv(content: bytes, max_rows: int = MAX_BATCH_ROWS) -> BatchFile:
    """Validate each row separately, so one bad row does not stop the others. Row numbers match a spreadsheet."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise BatchFileError("The file is not UTF-8 text. Save it as CSV UTF-8, then upload it again.") from error
    first = next((line for line in text.splitlines() if line.strip()), "")
    # Spreadsheets in regions with a decimal comma separate the columns with semicolons.
    semicolons = first.count(";") > first.count(",")
    try:
        lines = [(number, cells) for number, cells in
                 enumerate(csv.reader(io.StringIO(text, newline=""), delimiter=";" if semicolons else ",", strict=True), start=1)
                 if any(cell.strip() for cell in cells)]
    except csv.Error as error:
        raise BatchFileError("The file is not a valid CSV file. Check its quotation marks.") from error
    if not lines:
        raise BatchFileError("The file is empty.")
    header, *data = lines
    columns = read_header(header[1])
    if not data:
        raise BatchFileError("The file has a header but no rows.")
    if len(data) > max_rows:
        raise BatchFileError(f"The file has {len(data):,} rows. Split it into files of up to {max_rows} rows.")

    result = BatchFile(ignored=[cell.strip() for index, cell in enumerate(header[1]) if index not in columns and cell.strip()])
    for number, cells in data:
        if len(cells) != len(header[1]):
            result.rejected.append({"Row": number, "Reason": f"Has {len(cells)} values, but the header has {len(header[1])}."})
            continue
        try:
            observation = BatchObservation.model_validate(
                {name: convert(name, cells[index], semicolons) for index, name in columns.items()})
        except ValidationError as error:
            fields = dict.fromkeys(item["loc"][0] for item in error.errors())
            result.rejected.append({"Row": number, "Reason": "; ".join(f"{LABELS[name]} {EXPECTED[name]}" for name in fields) + "."})
        else:
            result.rows.append(number)
            result.observations.append(observation)
    return result


def result_table(file: BatchFile, response: BatchResponse) -> pd.DataFrame:
    """Join readings with their results and put the highest failure score first."""
    table = pd.DataFrame([{
        "Row": number, "Machine": observation.machine_id, "Failure score": item.failure_probability,
        "Decision": "Failure alert" if item.alert else "Normal",
        "Anomaly": {None: "Not checked", True: "Anomaly", False: "In range"}[item.is_anomaly],
        "Anomaly score": item.anomaly_score, "Largest effect": effect(item.leading),
        **{FIELD_LABELS[name]: getattr(observation, name) for name in FIELDS},
        "Prediction ID": item.prediction_id,
    } for number, observation, item in zip(file.rows, file.observations, response.items, strict=True)])
    table = table.sort_values(["Failure score", "Row"], ascending=[False, True], ignore_index=True)
    return table.drop(columns=[name for name in ("Machine", "Prediction ID") if table[name].isna().all()])


def effect(item: FeatureContribution | None) -> str:
    if item is None:
        return "Not available"
    label, value = describe(item)
    return f"{label} ({value}) {'raises' if item.contribution > 0 else 'lowers'} the score"


def export_csv(table: pd.DataFrame, response: BatchResponse) -> bytes:
    """Write the results with their threshold and model. No cell can start a spreadsheet formula."""
    exported = table.assign(**{
        "Alert threshold": response.decision_threshold, "Model run ID": response.model_run_id,
        "Model version": response.model_version,
    })
    return exported.to_csv(index=False).encode("utf-8-sig")
