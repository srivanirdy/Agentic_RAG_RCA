import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Agentic Microservice RCA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results" / "agent_reports"


st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(135deg,#f5f7ff 0%,#eef9ff 48%,#f7f3ff 100%);}
    [data-testid="stSidebar"] {background: linear-gradient(180deg,#182848,#4b6cb7);}
    [data-testid="stSidebar"] * {color:white;}
    .hero {padding:1.6rem 1.8rem;border-radius:22px;color:white;
           background:linear-gradient(120deg,#5b2be0,#1378d4,#00a6a6);
           box-shadow:0 12px 30px rgba(36,61,122,.22);margin-bottom:1.2rem;}
    .hero h1 {margin:0;font-size:2.25rem}.hero p {margin:.5rem 0 0;opacity:.94}
    .card {background:white;border:1px solid #e5eaf3;border-radius:16px;
           padding:1rem 1.1rem;box-shadow:0 5px 18px rgba(25,44,89,.08);height:100%;}
    .good {background:#eafaf1;border-left:6px solid #21a366;padding:1rem;border-radius:12px;}
    .warn {background:#fff5e6;border-left:6px solid #ff9f1c;padding:1rem;border-radius:12px;}
    .bad {background:#ffeded;border-left:6px solid #e63946;padding:1rem;border-radius:12px;}
    .source {display:inline-block;padding:.2rem .55rem;border-radius:999px;background:#e9e5ff;
             color:#4c2bbd;font-weight:700;font-size:.78rem;margin-right:.4rem;}
    .small {color:#65748b;font-size:.9rem;}
    div[data-testid="stMetric"] {background:white;border:1px solid #e5eaf3;padding:.8rem;
                                 border-radius:14px;box-shadow:0 4px 14px rgba(25,44,89,.07);}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_csv(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


@st.cache_data
def read_report(incident_id: str):
    path = RESULTS_DIR / f"{incident_id}_rca_report.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    return payload.get("report", payload)


def normalize_uploaded_report(payload):
    if isinstance(payload, dict) and "report" in payload:
        payload = payload["report"]
    required = {"incident_id", "predicted_root_cause", "explanation"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError(
            "The JSON must contain incident_id, predicted_root_cause, and explanation."
        )
    return payload


def failure_conclusion(report: dict, actual_service=None, validated_service=None):
    predicted = report.get("predicted_root_cause", "Unknown")
    final_service = validated_service or predicted
    confidence = float(report.get("confidence", 0) or 0)
    downstream = report.get("downstream_services", []) or []
    explanation = report.get("explanation", "No explanation was generated.")

    if actual_service:
        correct = str(final_service) == str(actual_service)
        status = "Correct diagnosis" if correct else "Needs review"
    else:
        correct = None
        status = "High-confidence diagnosis" if confidence >= 0.8 else "Review recommended"

    downstream_text = ", ".join(map(str, downstream)) if downstream else "No downstream service listed"
    return {
        "root_cause": final_service,
        "confidence": confidence,
        "status": status,
        "correct": correct,
        "why": explanation,
        "impact": downstream_text,
    }


def show_evidence(report: dict):
    evidence = report.get("supporting_evidence", []) or []
    if not evidence:
        st.info("No supporting evidence was included in this report.")
        return
    source_filter = st.multiselect(
        "Filter evidence source",
        sorted({str(item.get("source", "unknown")).title() for item in evidence}),
        default=sorted({str(item.get("source", "unknown")).title() for item in evidence}),
    )
    for item in evidence:
        source = str(item.get("source", "unknown")).title()
        if source not in source_filter:
            continue
        service = item.get("service", "Unknown")
        finding = item.get("finding", "")
        value = item.get("value")
        value_text = "Not reported" if value is None else value
        st.markdown(
            f"<div class='card'><span class='source'>{source}</span>"
            f"<b>{service}</b><br><span class='small'>{finding}</span><br>"
            f"<b>Evidence value:</b> {value_text}</div><br>",
            unsafe_allow_html=True,
        )


def show_ranking(report: dict):
    ranking = pd.DataFrame(report.get("top_services", []) or [])
    if ranking.empty:
        st.info("No service ranking is available.")
        return
    ranking = ranking.sort_values("rank")
    st.dataframe(ranking, use_container_width=True, hide_index=True)
    if "probability" in ranking:
        fig = px.bar(
            ranking,
            x="probability",
            y="service",
            orientation="h",
            color="probability",
            color_continuous_scale="Viridis",
            text_auto=".3f",
            title="Root-cause probability by service",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=370)
        st.plotly_chart(fig, use_container_width=True)


def show_report(report: dict, actual_service=None, validated_service=None):
    conclusion = failure_conclusion(report, actual_service, validated_service)
    confidence = conclusion["confidence"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Incident", report.get("incident_id", "Uploaded report"))
    c2.metric("Root cause", conclusion["root_cause"])
    c3.metric("Confidence", f"{confidence:.1%}")
    c4.metric("Result", conclusion["status"])

    css_class = "good" if conclusion["correct"] is not False else "warn"
    st.markdown(
        f"<div class='{css_class}'><h3>Conclusion</h3>"
        f"<b>{conclusion['root_cause']}</b> is the most likely originating service. "
        f"Confidence: <b>{confidence:.1%}</b>.</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Why did the failure happen?")
    st.write(conclusion["why"])

    if actual_service:
        st.caption(f"Ground truth: {actual_service} · Validated prediction: {conclusion['root_cause']}")

    tabs = st.tabs(["🔎 Evidence", "📊 Service ranking", "🧭 Impact", "🛠 Recommendations", "📄 Report"])
    with tabs[0]:
        show_evidence(report)
    with tabs[1]:
        show_ranking(report)
    with tabs[2]:
        services = report.get("downstream_services", []) or []
        if services:
            st.warning("Potential downstream impact: " + ", ".join(map(str, services)))
        else:
            st.info("No downstream services were identified in this report.")
    with tabs[3]:
        recommendations = report.get("recommendations", []) or []
        if recommendations:
            for index, recommendation in enumerate(recommendations, 1):
                st.markdown(f"**{index}.** {recommendation}")
        else:
            st.info("No recommendations were generated.")
    with tabs[4]:
        st.json(report)
        st.download_button(
            "Download RCA report",
            json.dumps(report, indent=2),
            file_name=f"{report.get('incident_id','uploaded')}_rca_report.json",
            mime="application/json",
        )


agentic = read_csv("agentic_rca_results.csv")
validated = read_csv("validated_agentic_rca_results.csv")
comparison = read_csv("final_system_comparison.csv")
service_perf = read_csv("agentic_service_performance.csv")

st.markdown(
    """
    <div class="hero">
      <h1>🧠 Multimodal Agentic RCA</h1>
      <p>Understand what failed, why it failed, which services were affected, and what to do next.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Explore",
    ["🏠 Overview", "🧪 Test an incident", "📤 Upload a report", "📈 Evaluation", "⚠️ Error analysis"],
)
st.sidebar.markdown("---")
st.sidebar.caption("RE3-OB · Metrics + Logs + Traces · Evidence-guided LLM agents")


if page == "🏠 Overview":
    st.subheader("One system, four complementary views")
    a, b, c, d = st.columns(4)
    a.metric("Incidents", len(validated) if not validated.empty else 30)
    b.metric("Telemetry sources", 3)
    coord = validated["original_correct"].mean() if "original_correct" in validated else 0
    hybrid = validated["validated_correct"].mean() if "validated_correct" in validated else 0
    c.metric("LLM coordinator", f"{coord:.1%}")
    d.metric("Validated hybrid", f"{hybrid:.1%}")

    st.markdown("### How a conclusion is produced")
    st.graphviz_chart(
        """
        digraph G {
          rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fontname="Arial"];
          I [label="Incident" fillcolor="#dfe8ff"];
          M [label="Metrics agent" fillcolor="#e4f7ed"];
          L [label="Logs agent" fillcolor="#fff1d6"];
          T [label="Traces agent" fillcolor="#f1e5ff"];
          B [label="ML ranking" fillcolor="#dff6ff"];
          C [label="LLM coordinator" fillcolor="#ffe3ec"];
          V [label="Evidence guardrail" fillcolor="#e8ffe5"];
          R [label="Conclusion" fillcolor="#d8f3dc"];
          I -> M; I -> L; I -> T; M -> C; L -> C; T -> C; B -> C; C -> V; V -> R;
        }
        """
    )
    st.info("Use **Test an incident** for saved experiments or **Upload a report** to inspect another RCA JSON document.")


elif page == "🧪 Test an incident":
    st.subheader("Test a saved incident")
    if validated.empty:
        st.error("No validated results were found. Run Notebook 4 first.")
        st.stop()
    ids = validated["incident_id"].dropna().astype(str).unique().tolist()
    selected = st.selectbox("Incident", ids)
    if st.button("Analyze incident", type="primary", use_container_width=True):
        st.session_state["selected_incident"] = selected
    selected = st.session_state.get("selected_incident", selected)
    row = validated.loc[validated["incident_id"].astype(str).eq(selected)].iloc[0]
    report = read_report(selected)
    if report:
        show_report(
            report,
            actual_service=row.get("actual_service"),
            validated_service=row.get("validated_prediction"),
        )
    else:
        st.error(f"Report not found for {selected}.")


elif page == "📤 Upload a report":
    st.subheader("Upload and explain an RCA result")
    st.write("Upload a JSON report produced by the agentic RCA pipeline. The dashboard will turn it into a readable conclusion.")
    uploaded = st.file_uploader("RCA JSON document", type=["json"])
    if uploaded:
        try:
            report = normalize_uploaded_report(json.load(uploaded))
            st.success("Report loaded successfully.")
            show_report(report)
        except Exception as exc:
            st.error(f"The report could not be read: {exc}")
    else:
        st.markdown(
            "<div class='card'><b>Expected document</b><br>Use an "
            "<code>incident_XXX_rca_report.json</code> file from "
            "<code>results/agent_reports</code>.</div>",
            unsafe_allow_html=True,
        )


elif page == "📈 Evaluation":
    st.subheader("Model and agent evaluation")
    if not comparison.empty:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        fig = px.bar(
            comparison,
            x="system",
            y="top1_accuracy",
            color="system",
            text_auto=".1%",
            title="Top-1 root-cause accuracy",
            color_discrete_sequence=["#3264d6", "#ff8c42", "#26a269"],
        )
        fig.update_layout(showlegend=False, yaxis_range=[0, 1.08])
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("final_system_comparison.csv was not found.")

    if not service_perf.empty:
        st.markdown("### Performance by root-cause service")
        st.dataframe(service_perf, use_container_width=True, hide_index=True)
        if {"actual_service", "top1_accuracy"}.issubset(service_perf.columns):
            fig = px.bar(
                service_perf,
                x="actual_service",
                y="top1_accuracy",
                color="actual_service",
                text_auto=".1%",
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig.update_layout(showlegend=False, yaxis_range=[0, 1.08])
            st.plotly_chart(fig, use_container_width=True)


else:
    st.subheader("Where did the coordinator struggle?")
    if validated.empty or "original_correct" not in validated:
        st.warning("Validated results are not available.")
        st.stop()
    errors = validated.loc[~validated["original_correct"].astype(bool)].copy()
    st.metric("Coordinator misclassifications", len(errors))
    if errors.empty:
        st.success("No coordinator errors were recorded.")
    else:
        wanted = [
            "incident_id", "actual_service", "original_prediction",
            "validated_prediction", "guardrail_decision", "supporting_sources",
        ]
        st.dataframe(errors[[c for c in wanted if c in errors]], use_container_width=True, hide_index=True)
        st.markdown(
            "<div class='warn'><b>What happened?</b><br>The coordinator sometimes selected a downstream "
            "service that displayed visible errors instead of the upstream service that originated the fault. "
            "The evidence guardrail checks for local metrics plus log or trace support before accepting an override.</div>",
            unsafe_allow_html=True,
        )

