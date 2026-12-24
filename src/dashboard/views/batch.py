"""Analyze the observations of a CSV file."""

from hashlib import sha256

import streamlit as st

from src.api.schemas import GUEST_BATCH_ROWS, MAX_BATCH_ROWS
from src.dashboard import access, client as api
from src.dashboard.batch import MAX_FILE_MB, SAMPLE, BatchFile, BatchFileError, export_csv, parse_csv, result_table
from src.dashboard.components import TABLE_COLUMNS, card, kpi, page_header, require_api


def show_file(file: BatchFile) -> None:
    """Describe what was read before the rows are analyzed."""
    st.markdown(f"**{len(file.observations):,}** rows are ready and **{len(file.rejected):,}** rows cannot be used.")
    if file.ignored:
        shown = ", ".join(file.ignored[:8]) + (" and others" if len(file.ignored) > 8 else "")
        # The names come from the file, so they are shown as plain text.
        st.text(f"Columns that are not used: {shown}")


page_header("Batch Analysis", "Upload readings of many machines and see which ones to inspect first.")
require_api()
may_save = access.can_write()
max_rows = MAX_BATCH_ROWS if may_save else GUEST_BATCH_ROWS

upload, notes = st.columns([3, 2])
with upload, card("batch_upload", "Upload a CSV file", height="stretch"):
    uploaded = st.file_uploader("CSV file", type="csv", max_upload_size=MAX_FILE_MB, key="batch_file",
                                help=f"UTF-8, up to {max_rows} rows and {MAX_FILE_MB} MB")
    file = failure = None
    if uploaded is not None:
        try:
            file = parse_csv(uploaded.getvalue(), max_rows)
        except BatchFileError as error:
            failure = str(error)
    if failure:
        st.error(failure)
    if file is not None:
        show_file(file)
    save = may_save and st.checkbox("Save the results to the prediction history", help="Saved rows also enter the drift report.")
    if not may_save:
        st.caption("Guest results are not saved. Download them to keep a copy.")
    submitted = st.button("Analyze file", type="primary", icon=":material/play_arrow:", width="stretch",
                          disabled=file is None or not file.observations)
with notes, card("batch_format", "File format", height="stretch"):
    st.markdown(
        f"- One row for each observation, up to {max_rows} rows\n"
        "- Six reading columns, named as in the sample or in the AI4I dataset\n"
        "- An optional `machine_id` column names the machine\n"
        "- Comma or semicolon separated. Semicolon files can use a decimal comma"
    )
    st.download_button("Download sample file", SAMPLE, "machineguard-sample.csv", "text/csv", icon=":material/download:",
                       on_click="ignore")

# Results belong to one file and one model. A different file or a new deployment hides them.
health = st.session_state.api_health
identity = file and (sha256(uploaded.getvalue()).hexdigest(), health.model_run_id, health.model_version)
if submitted:
    st.session_state.pop("batch_result", None)
    try:
        with st.spinner("Analyzing the file"), api.create_client() as client:
            st.session_state.batch_result = (identity, api.analyze_batch(client, file.observations, save))
    except api.DashboardAPIError as error:
        st.error(str(error))

stored, response = st.session_state.get("batch_result", (None, None))
if file is not None and response is not None and stored == identity:
    alerts, anomalies = sum(item.alert for item in response.items), sum(bool(item.is_anomaly) for item in response.items)
    count = len(response.items)
    analyzed, risk, unusual, skipped = st.columns(4, gap="small")
    with analyzed:
        kpi("batch_rows", "Rows analyzed", f"{count:,}", "Saved to the history" if response.saved else "Not saved", "good")
    with risk:
        kpi("batch_alerts", "Failure alerts", f"{alerts:,}", f"Score at or above {response.decision_threshold:.2%}",
            "danger" if alerts else "good", "red" if alerts else "gray")
    with unusual:
        kpi("batch_anomalies", "Anomalies", f"{anomalies:,}",
            "Detector unavailable" if response.anomaly_threshold is None else "Unusual readings",
            "warning" if anomalies else "good", "orange" if anomalies else "gray")
    with skipped:
        kpi("batch_rejected", "Rows not used", f"{len(file.rejected):,}", "See the reasons below" if file.rejected else "All rows valid",
            "warning" if file.rejected else "good", "orange" if file.rejected else "gray")
    with card("batch_results", "Results", "Highest failure score first. Row numbers match the uploaded file."):
        table = result_table(file, response)
        # The labels use the same colors as the other prediction tables. The download keeps plain text.
        shown = table.assign(**{name: [[label] for label in table[name]] for name in ("Decision", "Anomaly")})
        st.dataframe(shown, hide_index=True, placeholder="", column_config={
            **TABLE_COLUMNS,
            "Failure score": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Largest effect": st.column_config.TextColumn(width="large"),
        })
        st.download_button("Download results", export_csv(table, response), "machineguard-results.csv", "text/csv",
                           icon=":material/download:", on_click="ignore")
        st.caption("The largest effect describes the model output. It does not identify the physical cause of a failure.")
if file is not None and file.rejected:
    with card("batch_problems", "Rows that were not used", "Correct these rows in the file, then upload it again."):
        st.dataframe(file.rejected, hide_index=True, column_config={
            "Row": st.column_config.NumberColumn(width=70), "Reason": st.column_config.TextColumn(width=900),
        })
