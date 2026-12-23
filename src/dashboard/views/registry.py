"""Show registered model versions and the state of every deployed service."""

import streamlit as st

from src.dashboard import client as api
from src.dashboard.components import card, kpi, page_header, require_api, short_id


METRICS = {
    "average_precision": "Average Precision", "roc_auc": "ROC-AUC", "precision": "Precision", "recall": "Recall", "f1": "F1",
}

page_header("Model Registry", "Registered model versions, the deployed model, and the state of each serving stage.")
require_api()

with api.create_client() as client:
    try:
        deployment = api.deployment(client)
    except api.DashboardAPIError as error:
        st.warning(str(error))
        st.stop()

model, registry, detector = deployment.model, deployment.registry, deployment.detector
serving, champion, versions, anomaly = st.columns(4)
with serving:
    kpi("serving", "Serving version", model.version or "Direct run", f"Run {short_id(model.run_id)}", "good")
with champion:
    if registry is None:
        kpi("champion", "Champion version", "Unknown", "Registry unavailable", "warning", "orange")
    elif registry.champion is None:
        kpi("champion", "Champion version", "None", "No champion registered")
    elif registry.champion == model.version:
        kpi("champion", "Champion version", registry.champion, "Deployed", "good", "green", ":material/check_circle:")
    else:
        kpi("champion", "Champion version", registry.champion, "Not the deployed version", "warning", "orange")
with versions:
    kpi("versions", "Registered versions", str(len(registry.versions)) if registry else "Unknown",
        registry.model if registry else "Registry unavailable")
with anomaly:
    if detector:
        kpi("detector", "Anomaly detector", f"Version {detector.version}", "Loaded", "good", "green", ":material/check_circle:")
    else:
        kpi("detector", "Anomaly detector", "Unavailable", "Prepare the detector", "warning", "orange")

with card("services", "Deployment status", "Live health of each serving stage. Optional stages run only during a model release."):
    st.table([{
        "Stage": service.stage, "Purpose": service.purpose,
        "Status": f":{service.color}-badge[{service.status}]",
        "Model": f"`{short_id(service.model_run_id)}`" if service.model_run_id else "None",
        "Detail": service.detail,
    } for service in api.service_status(st.session_state.api_health)], border="horizontal", hide_index=True)

registered, benchmark = st.columns([5, 3])
with registered, card("versions", "Registered versions", height="stretch"):
    if registry is None:
        st.warning(deployment.registry_error)
    elif registry.versions:
        st.table([{
            "Version": item.version, "Run ID": f"`{short_id(item.run_id)}`", "Registry status": item.status,
            "Role": " ".join(badge for badge in (
                ":green-badge[Champion]" if item.version == registry.champion else "",
                ":blue-badge[Serving]" if item.version == model.version else "",
            ) if badge) or "Candidate or previous",
        } for item in registry.versions], border="horizontal", hide_index=True)
    else:
        st.info("No versions are registered. This deployment serves a verified benchmark run directly.")
with benchmark, card("metrics", "Benchmark results", "Recorded with the deployed model on the synthetic AI4I data.",
                     height="stretch"):
    recorded = [{
        "Metric": label, "Validation": model.metrics.get(f"validation_{name}"), "Test": model.metrics.get(f"test_{name}"),
    } for name, label in METRICS.items()]
    if any(row["Validation"] is not None or row["Test"] is not None for row in recorded):
        st.dataframe(recorded, hide_index=True, column_config={
            name: st.column_config.NumberColumn(format="%.4f") for name in ("Validation", "Test")
        })
    else:
        st.info("The deployed run has no recorded benchmark metrics.")

with st.expander("Full identifiers"):
    for label, value in {
        "Model run ID": model.run_id, "Model source commit": model.source_commit, "Dataset SHA-256": model.dataset_sha256,
        "Anomaly detector run ID": detector.run_id if detector else None, "Image source commit": deployment.image_revision,
    }.items():
        st.caption(label)
        st.code(value or "Not recorded", language=None)
