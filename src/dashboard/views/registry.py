"""Show registered model versions, their evidence, and the state of every serving stage."""

import streamlit as st

from src.api.schemas import GateEvidence, SourcePromotion, VersionDetail
from src.dashboard import client as api
from src.dashboard.components import (
    FAMILIES, card, kpi, page_header, require_api, services_table, short_id, utc_time,
)


METRICS = {
    "average_precision": "Average Precision", "roc_auc": "ROC-AUC", "precision": "Precision", "recall": "Recall", "f1": "F1",
}

OPERATIONS = {
    "bootstrap": "Initial champion", "evaluation": "Evaluation only", "promotion": "Promotion", "rollback": "Rollback",
}
PROMOTION_STATES = {
    "none": ("Nothing approved", "gray"), "approved": ("Approved for staging", "blue"), "production": ("In production", "green"),
    "pending": ("Decision pending", "orange"), "inconsistent": ("Needs review", "red"),
}


def show_metrics(metrics: dict[str, float], evidence: GateEvidence | None = None) -> None:
    """Compare the benchmark results with the champion that the promotion gate used."""
    champion = evidence.champion_metrics if evidence else None
    rows = [{
        "Metric": label, "Validation": metrics.get(f"validation_{name}"), "Test": metrics.get(f"test_{name}"),
        **({f"Version {evidence.compared_with} validation": champion.get(name)} if champion else {}),
    } for name, label in METRICS.items()]
    if all(row["Validation"] is None and row["Test"] is None for row in rows):
        st.info("This run has no recorded benchmark metrics.")
        return
    st.dataframe(rows, hide_index=True, placeholder="Unavailable", column_config={
        name: st.column_config.NumberColumn(format="%.4f") for name in rows[0] if name != "Metric"
    })


def show_evidence(detail: VersionDetail) -> None:
    evidence = detail.evidence
    if evidence is None:
        st.info(detail.evidence_error or "No gate evidence is recorded for this version.")
        return
    eligible = evidence.decision == "eligible"
    st.markdown(
        f"**{OPERATIONS.get(evidence.operation, evidence.operation)}** · "
        f":{'green' if eligible else 'red'}-badge[{evidence.decision.capitalize()}] · {utc_time(evidence.evaluated_at)} UTC"
    )
    facts = [f"{evidence.metrics.get('true_positives', 0):.0f} validation failures detected",
             f"{evidence.metrics.get('false_positives', 0):.0f} false alarms against a budget of {evidence.false_positive_budget}"]
    if evidence.compared_with:
        facts.append(f"compared with version {evidence.compared_with}")
    if evidence.replaced_version:
        facts.append(f"replaced version {evidence.replaced_version}")
    st.caption(", ".join(facts) + ".")
    for reason in evidence.reasons:
        st.warning(reason)


def show_promotion(state: SourcePromotion) -> None:
    label, color = PROMOTION_STATES[state.status]
    st.markdown(f"**{state.source.capitalize()} feedback** · :{color}-badge[{label}]")
    st.caption(f"Approved version {state.approved_version or 'none'} · Production version {state.production_version or 'none'}")
    if not (state.promotion_id or state.decisions):
        return
    with st.expander(f"Promotion evidence from {state.source} feedback"):
        for name, value in {"Promotion ID": state.promotion_id, "Approval run ID": state.approval_run_id}.items():
            st.caption(name)
            st.code(value or "None active", language=None)
        if state.reviews:
            st.caption("Reviewed traffic stages")
            st.dataframe([{"Traffic": f"{item.percentage}%", "Review run ID": item.run_id, "Rollout ID": item.rollout_id}
                          for item in state.reviews], hide_index=True)
        if state.decisions:
            st.caption("Decisions, newest first")
            st.dataframe([{
                "Recorded (UTC)": utc_time(item.recorded_at), "Action": item.action.capitalize(), "State": item.state.capitalize(),
                "Model version": item.model_version or "Benchmark champion", "Promotion ID": item.promotion_id,
            } for item in state.decisions], hide_index=True, placeholder="None")


page_header("Model Registry", "Registered model versions, the deployed model, and the state of each serving stage.")
require_api()

with api.create_client() as client:
    try:
        deployment = api.deployment(client)
    except api.DashboardAPIError as error:
        st.warning(str(error))
        st.stop()
    try:
        promotions, promotions_error = api.promotions(client), None
    except api.DashboardAPIError as error:
        promotions, promotions_error = [], str(error)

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

if registry and registry.champion and registry.champion != model.version:
    st.warning(
        f"Version {registry.champion} is the champion, but this API serves "
        f"{f'version {model.version}' if model.version else 'an unregistered run'}. The champion is the version approved in the "
        "registry. The serving version is the one loaded by the API, and it changes only when the champion is deployed.",
        icon=":material/compare_arrows:",
    )

services = api.service_status(st.session_state.api_health)
with card("services", "Deployment status", "Live health of each serving stage. Optional stages run only during a model release."):
    services_table(services)
    identified = [service for service in services if service.identity]
    if identified:
        with st.expander("Release identity of the running stages"):
            for service in identified:
                st.markdown(f"**{service.stage}**")
                st.dataframe([{"Identity": name, "Value": value} for name, value in service.identity.items()], hide_index=True)

registered, governance = st.columns([5, 3])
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
with governance, card("promotions", "Feedback model promotion", height="stretch"):
    if promotions_error:
        st.warning(promotions_error)
    for state in promotions:
        show_promotion(state)
    st.caption("This page is read-only. Promotion and rollback need the reviewed command-line steps.")

with card("version_detail", "Model run and evidence"):
    detail = None
    if registry and registry.versions:
        numbers = [item.version for item in registry.versions]
        choice = st.selectbox("Registry version", numbers, index=numbers.index(registry.champion) if registry.champion in numbers else 0,
                              width=220)
        with api.create_client() as client:
            try:
                detail = api.version_detail(client, choice)
            except api.DashboardAPIError as error:
                st.warning(str(error))
        shown = detail
    else:
        st.caption("Benchmark results of the served run, recorded on the synthetic AI4I data.")
        shown = model
    if shown:
        results, evidence = st.columns(2)
        with results:
            show_metrics(shown.metrics, detail.evidence if detail else None)
        with evidence:
            family = FAMILIES.get(shown.model_family, shown.model_family or "Unknown model")
            limit = "not recorded" if shown.decision_threshold is None else f"{shown.decision_threshold:.2%}"
            st.markdown(f"**{family}** · alert threshold {limit}")
            if detail:
                show_evidence(detail)
                if detail.previous_champion:
                    st.caption(f"Previous champion: version {detail.previous_champion}. A rollback restores it.")
            else:
                st.info("Gate evidence exists only for registered versions.")
        with st.expander("Full identifiers"):
            for label, value in {
                "Model run ID": shown.run_id, "Model source commit": shown.source_commit, "Dataset SHA-256": shown.dataset_sha256,
                **({"Model manifest SHA-256": detail.manifest_sha256,
                    "Gate evidence": detail.evidence.path if detail.evidence else None} if detail else {}),
                "Anomaly detector run ID": detector.run_id if detector else None,
                "Application build commit": deployment.image_revision,
            }.items():
                st.caption(label)
                st.code(value or "Not recorded", language=None)

st.caption(f"App version {deployment.api_version} · "
           + (f"Build commit {short_id(deployment.image_revision)}" if deployment.image_revision else "Running from a local source checkout"))
