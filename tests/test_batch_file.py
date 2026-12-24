import csv
import io

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydantic")

from src.api.schemas import BatchItem, BatchResponse, FeatureContribution
from src.dashboard.batch import MAX_BATCH_ROWS, SAMPLE, BatchFileError, export_csv, parse_csv, result_table


HEADER = "machine_type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min"
ROW = "M,298.1,308.6,1551,42.8,0"
AI4I = "UDI,Product ID,Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min],Machine failure"


def test_sample_ai4i_and_semicolon_files_give_the_same_readings():
    sample = parse_csv(SAMPLE.encode())
    assert sample.rows == [2, 3, 4, 5] and not sample.rejected and sample.observations[0].machine_id == "Press-01"
    ai4i = parse_csv(f"\ufeff{AI4I}\r\n1,L14860,L,298.1,308.6,1551,42.8,0,0\r\n".encode())
    assert ai4i.ignored == ["UDI", "Product ID", "Machine failure"]
    semicolon = parse_csv(f"{HEADER.replace(',', ';')}\nl;298,1;308,6;1551,0;42,8;0\n".encode())
    readings = sample.observations[0].model_dump(exclude={"machine_id"})
    assert ai4i.observations[0].model_dump(exclude={"machine_id"}) == readings
    assert semicolon.observations[0].model_dump(exclude={"machine_id"}) == readings


@pytest.mark.parametrize("row, reason", [
    ("X,298.1,308.6,1551,42.8,0", "Product type must be L, M, or H."),
    ("M,,308.6,1551,42.8,0", "Air temperature must be a number above 0."),
    ("M,298.1,nan,1551,1e999,0", "Process temperature must be a number above 0; Torque must be a number of 0 or more."),
    ("M,298.1,308.6,1551.5,42.8,-1",
     "Rotational speed must be a whole number above 0; Tool wear must be a whole number of 0 or more."),
    ("M,298.1,308.6,1551,=1+1,0", "Torque must be a number of 0 or more."),
    ("M,298.1,308.6,1551,42.8", "Has 5 values, but the header has 6."),
    ('M,298.1,308.6,"1,551",42.8,0', "Rotational speed must be a whole number above 0."),
])
def test_a_bad_row_is_reported_and_the_others_are_kept(row, reason):
    # The empty line keeps the spreadsheet row numbers in step.
    result = parse_csv(f"{HEADER}\n{ROW}\n\n{row}\n{ROW}\n".encode())
    assert result.rejected == [{"Row": 4, "Reason": reason}] and result.rows == [2, 5]


@pytest.mark.parametrize("content, message", [
    (b"", "is empty"), (b"\n \n", "is empty"), (HEADER.encode(), "no rows"),
    (f"{HEADER}\n{ROW}".encode("utf-16"), "not UTF-8"), (f'{HEADER}\n"M,298.1'.encode(), "quotation marks"),
    (b"PK\x03\x04\x00\x00\x08", "no column for|not"),
    (f"{HEADER.replace('torque_nm,', '')}\n".encode(), "no column for torque_nm"),
    (f"{HEADER},Torque [Nm]\n{ROW},1\n".encode(), "more than one column for torque_nm"),
    ((HEADER + f"\n{ROW}" * (MAX_BATCH_ROWS + 1)).encode(), "501 rows"),
])
def test_a_broken_file_is_explained(content, message):
    with pytest.raises(BatchFileError, match=message):
        parse_csv(content)


@pytest.mark.parametrize("name", ["=HYPERLINK(1)", "+1", "-1", "@SUM(1)", "\tx", "a\nb", "x" * 41, "<b>"])
def test_exported_cells_cannot_start_a_formula(name):
    content = io.StringIO()
    writer = csv.writer(content)
    writer.writerow(["machine_id", *HEADER.split(",")])
    writer.writerow([name, *ROW.split(",")])
    writer.writerow(["Press 1", *ROW.split(",")])
    file = parse_csv(content.getvalue().encode())
    if name == "\tx":
        # Outer spaces are removed, which leaves a safe name.
        assert [item.machine_id for item in file.observations] == ["x", "Press 1"]
        return
    assert file.rows == [3] and file.rejected[0]["Reason"].startswith("Machine must start")
    response = BatchResponse(model_run_id="run", decision_threshold=0.5, saved=False, items=[BatchItem(
        failure_probability=0.25, alert=False, anomaly_score=0.4, is_anomaly=False,
        leading=FeatureContribution(feature="tool_wear_min", value=0, contribution=-2.0),
    )])
    exported = export_csv(result_table(file, response), response).decode("utf-8-sig")
    cells = [cell for row in csv.reader(io.StringIO(exported)) for cell in row]
    assert "Press 1" in cells and not [cell for cell in cells if cell.startswith(("=", "+", "-", "@", "\t", "\r"))]
