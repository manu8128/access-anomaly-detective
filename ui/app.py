"""
app.py
------
Streamlit UI for the Access Anomaly Detective.

Two tabs:
  1. Analyst Chat      — conversational RAG interface with source citations
  2. Anomaly Dashboard — proactive scan showing all detected violations

Run:
    streamlit run ui/app.py
"""

import os
import sys
import json
from dataclasses import asdict

# Project root must be on path before importing `reasoning.*` (Streamlit runs ui/app.py as script).
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from reasoning.anomaly_detector import AnomalyDetector, get_risk_score

# ── page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Access Anomaly Detective",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { padding-top: 1rem; }
  .source-card {
    background: #f8f9fa; border: 1px solid #e9ecef;
    border-radius: 8px; padding: 10px 14px;
    margin: 6px 0; font-size: 13px;
  }
  .risk-critical { border-left: 4px solid #dc3545; }
  .risk-high     { border-left: 4px solid #fd7e14; }
  .risk-medium   { border-left: 4px solid #ffc107; }
  .risk-low      { border-left: 4px solid #28a745; }
  .anomaly-badge {
    display: inline-block; padding: 2px 8px;
    border-radius: 12px; font-size: 11px;
    font-weight: 600; margin: 2px;
  }
  .badge-sod        { background: #f8d7da; color: #721c24; }
  .badge-orphan     { background: #fff3cd; color: #856404; }
  .badge-dormant    { background: #d1ecf1; color: #0c5460; }
  .badge-overpriv   { background: #e2d9f3; color: #432874; }
  .badge-afterhours { background: #fde8d8; color: #7d3c00; }
  .metric-card {
    background: #ffffff; border: 1px solid #e9ecef;
    border-radius: 8px; padding: 16px; text-align: center;
  }
  .stat-number { font-size: 32px; font-weight: 700; margin: 0; }
  .stat-label  { font-size: 13px; color: #6c757d; margin: 0; }
  .strategy-badge {
    display: inline-block; padding: 2px 10px;
    border-radius: 12px; font-size: 11px;
    font-weight: 600; background: #e8f4fd; color: #1565c0;
  }
</style>
""", unsafe_allow_html=True)

# ── cached resources ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Initialising chain...")
def get_chain():
    from reasoning.chain import AccessAnomalyChain
    return AccessAnomalyChain(verbose=False)


@st.cache_resource(show_spinner="Connecting to Qdrant...")
def get_qdrant_client():
    from qdrant_client import QdrantClient
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


@st.cache_resource(show_spinner="Initialising anomaly scanner...")
def get_detector() -> AnomalyDetector:
    """Shared proactive scanner — same filters and risk logic as the API."""
    return AnomalyDetector(get_qdrant_client())


# ── helpers ───────────────────────────────────────────────────────────────────

BADGE_CLASSES = {
    "sod_violation":     ("badge-sod",        "SoD Violation"),
    "orphaned_account":  ("badge-orphan",      "Orphaned Account"),
    "dormant_access":    ("badge-dormant",     "Dormant Access"),
    "over_privileged":   ("badge-overpriv",    "Over-Privileged"),
    "after_hours_access":("badge-afterhours",  "After-Hours"),
}


def anomaly_badges(anomaly_types: list) -> str:
    if not anomaly_types:
        return "<span style='color:#aaa;font-size:12px'>None detected</span>"
    html = []
    for at in anomaly_types:
        cls, label = BADGE_CLASSES.get(at, ("badge-dormant", at.replace("_", " ").title()))
        html.append(f'<span class="anomaly-badge {cls}">{label}</span>')
    return " ".join(html)


def risk_border(score) -> str:
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0
    if score >= 6:
        return "risk-critical"
    if score >= 4:
        return "risk-high"
    if score >= 2:
        return "risk-medium"
    return "risk-low"


def strategy_label(strategy: str) -> str:
    return {"filter_only": "Filter", "semantic_only": "Semantic", "hybrid": "Hybrid"}.get(strategy, strategy)

# ── sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🔍 Access Anomaly Detective")
        st.markdown("*AI-powered IGA audit assistant*")
        st.divider()

        st.markdown("#### System Status")
        try:
            client = get_qdrant_client()
            info = client.get_collection("access_anomaly_detective")
            st.success(f"Qdrant — {info.points_count} records indexed")
        except Exception as e:
            st.error(f"Qdrant unavailable:\n{e}")
            st.stop()

        llm_provider = os.getenv("LLM_PROVIDER", "ollama").upper()
        llm_model = (
            os.getenv("OLLAMA_MODEL", "llama3.2")
            if llm_provider == "OLLAMA"
            else os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        )
        st.info(f"LLM: {llm_provider} / {llm_model}")

        st.divider()
        st.markdown("#### Query Settings")
        top_k = st.slider(
            "Results to retrieve", min_value=3, max_value=15, value=8,
            help="Max users fetched per query. Higher = more context, slower response."
        )

        st.divider()
        st.markdown("#### Example Queries")
        examples = [
            "List all terminated users with active roles",
            "Which users have SoD violations?",
            "Finance analysts with critical access",
            "Dormant roles unused for 90+ days",
            "Summarise the overall access risk",
            "Who logged in after hours?",
            "Which IT users have AWS Admin access?",
        ]
        for q in examples:
            if st.button(q, use_container_width=True, key=f"ex_{hash(q)}"):
                st.session_state["pending_query"] = q

        st.divider()
        if st.button("Clear conversation", use_container_width=True, type="secondary"):
            st.session_state["messages"] = []
            st.session_state["sources_history"] = []
            get_chain().clear_history()
            st.rerun()

        # RAGAS scores (if evaluation has been run)
        _render_ragas_scores_sidebar()

    return top_k


def _render_ragas_scores_sidebar():
    report_path = os.path.join(
        os.path.dirname(__file__), "..", "evaluation", "results", "ragas_report.json"
    )
    if not os.path.exists(report_path):
        return
    try:
        with open(report_path) as f:
            report = json.load(f)
        agg = report.get("aggregate", {})
        if not agg:
            return
        st.divider()
        st.markdown("#### RAGAS Evaluation")
        for metric, stats in agg.items():
            score = stats.get("mean", 0)
            passed = stats.get("passed", False)
            icon = "✅" if passed else "⚠️"
            label = metric.replace("_", " ").title()
            st.markdown(f"{icon} **{label}:** `{score:.3f}`")
        st.caption(
            f"{report.get('n_questions','?')} questions · {report.get('llm_model','?')}"
        )
    except Exception:
        pass

# ── tab 1: chat ───────────────────────────────────────────────────────────────

def render_chat_tab(top_k: int):
    st.markdown("### Analyst Chat")
    st.markdown(
        "Ask natural language questions about user access, violations, and risk. "
        "Every answer is grounded in retrieved access records with citations."
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "sources_history" not in st.session_state:
        st.session_state["sources_history"] = []

    # Render history
    for i, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                idx = i // 2
                if idx < len(st.session_state["sources_history"]):
                    _render_response_meta(st.session_state["sources_history"][idx])

    # Pending query from sidebar or dashboard button
    pending = st.session_state.pop("pending_query", None)
    user_input = st.chat_input("Ask about access violations, users, or risk...") or pending

    if user_input:
        st.session_state["messages"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analysing access records..."):
                chain = get_chain()
                result = chain.ask(user_input, top_k=top_k)

            st.markdown(result.answer)

            meta = {
                "strategy":    result.strategy_used,
                "total_found": result.total_found,
                "latency_ms":  result.latency_ms,
                "sources":     result.sources,
            }
            st.session_state["sources_history"].append(meta)
            _render_response_meta(meta)

        st.session_state["messages"].append(
            {"role": "assistant", "content": result.answer}
        )


def _render_response_meta(meta: dict):
    sources  = meta.get("sources", [])
    strategy = meta.get("strategy", "")
    found    = meta.get("total_found", 0)
    latency  = meta.get("latency_ms", 0)

    c1, c2, _ = st.columns([1, 1, 3])
    with c1:
        st.markdown(
            f'<span class="strategy-badge">{strategy_label(strategy)} retrieval</span>',
            unsafe_allow_html=True,
        )
    with c2:
        st.caption(f"{found} records · {latency}ms")

    if sources:
        with st.expander(f"View {len(sources)} source record(s)"):
            for s in sources:
                risk  = s.get("risk_score", 0)
                rc    = risk_border(risk)
                badges = anomaly_badges(s.get("anomaly_types", []))
                st.markdown(
                    f"""<div class="source-card {rc}">
                      <strong>{s.get('name','?')} ({s.get('user_id','')})</strong>
                      &nbsp;
                      <span style="color:#6c757d;font-size:12px">
                        {s.get('department','')} · {s.get('job_title','')} ·
                        {s.get('status','').upper()}
                      </span><br/>
                      <span style="color:#6c757d;font-size:12px">
                        Risk: <strong>{risk}/10</strong> &nbsp;|&nbsp;
                        Similarity: {s.get('similarity',0):.3f}
                      </span><br/>{badges}
                    </div>""",
                    unsafe_allow_html=True,
                )

# ── tab 2: dashboard ──────────────────────────────────────────────────────────

def render_dashboard_tab():
    st.markdown("### Anomaly Dashboard")
    st.markdown(
        "Proactive scan across all 500 user records. "
        "Results are retrieved directly from Qdrant payload filters — no LLM required."
    )

    @st.cache_data(ttl=300, show_spinner="Scanning for anomalies...")
    def fetch_counts():
        org = get_detector().summary()
        by = org.by_type
        return {
            "sod":        by.get("sod_violation", 0),
            "orphaned":   by.get("orphaned_account", 0),
            "dormant":    by.get("dormant_access", 0),
            "critical":   by.get("over_privileged", 0),
            "afterhours": by.get("after_hours_access", 0),
            "anomalous":  org.total_anomalous_users,
        }

    counts = fetch_counts()

    # Metric row
    cols = st.columns(6)
    cards = [
        ("SoD Violations",    counts["sod"],        "#dc3545"),
        ("Orphaned Accounts", counts["orphaned"],   "#fd7e14"),
        ("Dormant Access",    counts["dormant"],    "#ffc107"),
        ("Critical Access",   counts["critical"],   "#6f42c1"),
        ("After-Hours",       counts["afterhours"], "#e83e8c"),
        ("Total Anomalous",   counts["anomalous"],  "#17a2b8"),
    ]
    for col, (label, val, colour) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<p class="stat-number" style="color:{colour}">{val}</p>'
                f'<p class="stat-label">{label}</p></div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # Selector + filters
    selected = st.selectbox("Select anomaly type to inspect", options=[
        "All Anomalies",
        "SoD Violations",
        "Orphaned Accounts",
        "Dormant Access",
        "Over-Privileged (Critical Access)",
        "After-Hours Access",
    ])

    _DASHBOARD_LABEL_TO_TYPE = {
        "All Anomalies":                     "all",
        "SoD Violations":                  "sod_violation",
        "Orphaned Accounts":               "orphaned_account",
        "Dormant Access":                  "dormant_access",
        "Over-Privileged (Critical Access)": "over_privileged",
        "After-Hours Access":              "after_hours_access",
    }

    @st.cache_data(ttl=300)
    def fetch_users(label: str) -> list:
        at = _DASHBOARD_LABEL_TO_TYPE[label]
        scan = get_detector().scan(at, limit=300)
        return [asdict(u) for u in scan.records]

    records = fetch_users(selected)
    st.markdown(f"**{len(records)} users** matched · *{selected}*")

    # Department filter
    depts = sorted({r.get("department", "Unknown") for r in records})
    dept_sel = st.multiselect("Filter by department", depts, placeholder="All departments")
    if dept_sel:
        records = [r for r in records if r.get("department") in dept_sel]

    # Severity filter — uses get_risk_score() so works with or without stored score
    sev_sel = st.selectbox(
        "Minimum risk score", ["All", "2+ (Medium)", "4+ (High)", "6+ (Critical)"]
    )
    min_risk = {"All": 0, "2+ (Medium)": 2, "4+ (High)": 4, "6+ (Critical)": 6}[sev_sel]
    records = [r for r in records if get_risk_score(r) >= min_risk]

    st.markdown(f"*Showing {len(records)} records after filters*")
    st.divider()

    if not records:
        st.info("No records match the selected filters.")
        return

    for r in records:
        risk       = get_risk_score(r)
        rc         = risk_border(risk)
        badges_html= anomaly_badges(r.get("anomaly_types", []))
        sod_pairs  = r.get("sod_violation_pairs", [])
        role_names = r.get("role_names", [])

        header = (
            f"{r.get('name','?')} ({r.get('user_id','')}) · "
            f"{r.get('department','')} · {r.get('job_title','')} · "
            f"Risk {risk}/10"
        )

        with st.expander(header, expanded=False):
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Identity**")
                st.markdown(
                    f"- **Status:** {r.get('status','').upper()}\n"
                    f"- **Email:** {r.get('email','N/A')}\n"
                    f"- **Location:** {r.get('location','N/A')}\n"
                    f"- **Hire date:** {r.get('hire_date','N/A')}\n"
                    f"- **Terminated:** {r.get('termination_date') or 'N/A'}\n"
                    f"- **Days since login:** {r.get('days_since_login','N/A')}\n"
                    f"- **After-hours logins:** {r.get('after_hours_count',0)}\n"
                    f"- **Denied attempts:** {r.get('denied_count',0)}"
                )

            with col_b:
                st.markdown("**Access posture**")
                st.markdown(
                    f"- **Total roles:** {r.get('role_count',0)}\n"
                    f"- **Dormant roles:** {r.get('dormant_role_count',0)}\n"
                    f"- **Systems:** {', '.join(r.get('systems_with_access',[]))}\n"
                    f"- **Has critical access:** {r.get('has_critical_access','false')}\n"
                    f"- **SoD violation:** {r.get('has_sod_violation','false')}\n"
                    f"- **Is orphaned:** {r.get('is_orphaned','false')}"
                )

            if role_names:
                st.markdown("**Roles assigned**")
                st.code(", ".join(role_names), language=None)

            if sod_pairs:
                st.markdown("**SoD conflicts**")
                for pair in sod_pairs:
                    if len(pair) >= 2:
                        st.error(f"⚡ {pair[0]} ↔ {pair[1]}")

            st.markdown("**Anomaly flags**")
            st.markdown(badges_html, unsafe_allow_html=True)

            if st.button(
                f"Deep-dive on {r.get('name','this user')} in Chat ↗",
                key=f"dive_{r.get('user_id','')}_{selected[:4]}",
            ):
                q = (
                    f"Provide a full access risk assessment for "
                    f"{r.get('name')} ({r.get('user_id')}), "
                    f"listing all violations and recommended remediation steps."
                )
                st.session_state["pending_query"] = q
                st.rerun()

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    top_k = render_sidebar()

    tab_chat, tab_dash = st.tabs(["💬 Analyst Chat", "📊 Anomaly Dashboard"])

    with tab_chat:
        render_chat_tab(top_k)

    with tab_dash:
        render_dashboard_tab()


if __name__ == "__main__":
    main()