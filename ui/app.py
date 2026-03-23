"""
GenAI Predictive Maintenance Agent — Main Streamlit Application
Runs 100% offline using Ollama + LangChain + ChromaDB + Whisper
"""
from __future__ import annotations
import os
import sys
import time
import json
import tempfile
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv

load_dotenv()

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GenAI Predictive Maintenance Agent",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Dark theme background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid rgba(255,255,255,0.1);
}

/* Cards */
.metric-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 20px;
    backdrop-filter: blur(10px);
    margin-bottom: 12px;
}

/* Risk badges */
.badge-high    { background:#ef5350; color:#fff; border-radius:8px; padding:3px 10px; font-weight:600; font-size:12px; }
.badge-medium  { background:#ff9800; color:#fff; border-radius:8px; padding:3px 10px; font-weight:600; font-size:12px; }
.badge-low     { background:#4caf50; color:#fff; border-radius:8px; padding:3px 10px; font-weight:600; font-size:12px; }

/* Work order card */
.wo-card {
    background: rgba(33, 150, 243, 0.08);
    border: 1px solid rgba(33, 150, 243, 0.3);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}

/* Alert box */
.alert-critical {
    background: rgba(239,83,80,0.15);
    border-left: 4px solid #ef5350;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.alert-warning {
    background: rgba(255,152,0,0.15);
    border-left: 4px solid #ff9800;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
}

/* Section header */
.section-header {
    font-size: 1.4rem;
    font-weight: 700;
    color: #e0e0ff;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(99,102,241,0.5);
}

/* JSON output */
.json-output {
    background: rgba(0,0,0,0.4);
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 10px;
    padding: 16px;
    font-family: 'Courier New', monospace;
    font-size: 13px;
    color: #a5f3fc;
    white-space: pre-wrap;
}

/* Prediction confidence bar */
.conf-bar-wrap { background:rgba(255,255,255,0.1); border-radius:999px; height:8px; width:100%; }
.conf-bar-fill { background:linear-gradient(90deg,#6366f1,#22d3ee); border-radius:999px; height:8px; }

/* Streamlit element overrides */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 12px 16px;
}
.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    border: 1px solid rgba(99,102,241,0.5);
}
.stSelectbox label, .stSlider label, .stNumberInput label, .stTextInput label {
    color: #b0b8cc !important;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)


# ── Session State Defaults ────────────────────────────────────────────────────
def init_session():
    defaults = {
        "language":          "English",
        "db_ingested":       False,
        "last_prediction":   None,
        "last_machine_id":   None,
        "last_query":        None,
        "work_orders":       [],
        "feedback_given":    set(),
        "voice_transcript":  "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ── Data Loader ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data():
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "maintenance_logs.csv")
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

@st.cache_data(ttl=300)
def load_inventory():
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "inventory.csv")
    return pd.read_csv(csv_path)

def get_latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values("timestamp")
          .groupby("machine_id")
          .last()
          .reset_index()
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 16px 0;">
        <div style="font-size:2.5rem;">🏭</div>
        <div style="font-size:1.1rem; font-weight:700; color:#e0e0ff;">GenAI PMA</div>
        <div style="font-size:0.75rem; color:#8892b0;">Predictive Maintenance Agent</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Language toggle
    lang = st.radio(
        "🌐 Language / भाषा",
        ["English", "Hindi"],
        index=0 if st.session_state.language == "English" else 1,
        horizontal=True,
    )
    st.session_state.language = lang

    st.divider()

    # Ingest data button
    if not st.session_state.db_ingested:
        st.warning("⚠️ Vector DB not loaded")
        if st.button("🔄 Load & Embed Logs", use_container_width=True, type="primary"):
            with st.spinner("Embedding machine logs into ChromaDB..."):
                try:
                    from agents.rag_pipeline import ingest_logs
                    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "maintenance_logs.csv")
                    n = ingest_logs(csv_path)
                    st.session_state.db_ingested = True
                    st.success(f"✅ Ingested {n} documents")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.success("✅ Vector DB Ready")

    st.divider()

    # Nav
    page = st.selectbox(
        "📋 Navigation",
        [
            "🗺️ Factory Heatmap",
            "🤖 AI Query (RAG)",
            "📊 Risk Scheduler",
            "💰 Budget Optimizer",
            "📋 Work Orders",
            "🔩 Inventory Alerts",
            "⚡ Energy & Carbon",
            "📄 Shift Report PDF",
            "🔄 Feedback & Learning",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    # System status
    st.markdown("**System Status**")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Machines", "12")
    with col2:
        try:
            df_tmp = load_data()
            snap = get_latest_snapshot(df_tmp)
            high = len(snap[snap["risk_level"] == "High"])
            st.metric("🔴 Critical", high)
        except:
            st.metric("🔴 Critical", "—")


# ── Load Data ────────────────────────────────────────────────────────────────
try:
    df_all = load_data()
    df_inv = load_inventory()
    snapshot = get_latest_snapshot(df_all)
except Exception as e:
    st.error(f"❌ Failed to load data: {e}")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: FACTORY HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
if "Heatmap" in page:
    st.markdown('<div class="section-header">🗺️ Factory Floor Heatmap</div>', unsafe_allow_html=True)

    lang_label = {
        "English": {"title": "Factory Status Overview", "click": "Click a cell to view machine details"},
        "Hindi":   {"title": "फ़ैक्टरी स्थिति अवलोकन", "click": "विवरण के लिए सेल पर क्लिक करें"},
    }[st.session_state.language]

    st.caption(lang_label["click"])

    risk_color_map = {"Low": "#4caf50", "Medium": "#ff9800", "High": "#ef5350"}

    # Build heatmap grid (4 zones × 3 machines)
    machines_by_zone = snapshot.groupby("location")
    zones = ["Zone-A", "Zone-B", "Zone-C", "Zone-D"]
    zone_data = {z: [] for z in zones}
    for _, row in snapshot.iterrows():
        zone_data.get(row["location"], zone_data["Zone-A"]).append(row)

    risk_num = {"Low": 1, "Medium": 2, "High": 3}

    # Create plotly heatmap
    machine_names = snapshot["machine_name"].tolist()
    risk_vals     = [risk_num[r] for r in snapshot["risk_level"].tolist()]
    scores        = snapshot.apply(
        lambda r: round(min((risk_num.get(r["risk_level"], 1) / 3) * 100, 100), 0),
        axis=1,
    ).tolist()
    hover_text = [
        f"<b>{row['machine_name']}</b><br>"
        f"ID: {row['machine_id']}<br>"
        f"Type: {row['machine_type']}<br>"
        f"Zone: {row['location']}<br>"
        f"Risk: {row['risk_level']}<br>"
        f"Failure: {row['failure_type']}<br>"
        f"Op. Hrs: {int(row['operating_hours'])}<br>"
        f"Vibration: {row['vibration_mms']} mm/s<br>"
        f"Power: {row['power_kw']} kW"
        for _, row in snapshot.iterrows()
    ]

    # 4 rows × 3 cols grid
    n = len(machine_names)
    cols_per_row = 3
    rows = (n + cols_per_row - 1) // cols_per_row
    grid_risk   = np.full((rows, cols_per_row), np.nan)
    grid_text   = [["" for _ in range(cols_per_row)] for _ in range(rows)]
    grid_hover  = [["" for _ in range(cols_per_row)] for _ in range(rows)]
    grid_names  = [["" for _ in range(cols_per_row)] for _ in range(rows)]

    for i, (name, rv, ht) in enumerate(zip(machine_names, risk_vals, hover_text)):
        r, c = divmod(i, cols_per_row)
        grid_risk[r][c]  = rv
        grid_text[r][c]  = name
        grid_hover[r][c] = ht
        grid_names[r][c] = name

    fig = go.Figure(data=go.Heatmap(
        z=grid_risk,
        text=grid_text,
        hovertext=grid_hover,
        hovertemplate="%{hovertext}<extra></extra>",
        texttemplate="%{text}",
        textfont={"size": 11, "color": "white"},
        colorscale=[
            [0.0,  "#1a1a2e"],
            [0.33, "#4caf50"],
            [0.66, "#ff9800"],
            [1.0,  "#ef5350"],
        ],
        showscale=True,
        colorbar=dict(
            title=dict(text="Risk", font=dict(color="white")),
            tickvals=[1, 2, 3],
            ticktext=["Low", "Medium", "High"],
            tickfont=dict(color="white"),
        ),
        zmin=1, zmax=3,
    ))

    fig.update_layout(
        title=dict(text=lang_label["title"], font=dict(color="white", size=16)),
        paper_bgcolor="rgba(0,0,0,0.0)",
        plot_bgcolor="rgba(0,0,0,0.2)",
        height=320,
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        margin=dict(l=20, r=20, t=50, b=10),
        font=dict(color="white"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    high_m   = len(snapshot[snapshot["risk_level"] == "High"])
    med_m    = len(snapshot[snapshot["risk_level"] == "Medium"])
    low_m    = len(snapshot[snapshot["risk_level"] == "Low"])
    avg_hrs  = int(snapshot["operating_hours"].mean())
    k1.metric("🔴 Critical", high_m,   delta=f"{high_m} machines")
    k2.metric("🟡 Warning",  med_m,    delta=f"{med_m} machines")
    k3.metric("🟢 Safe",     low_m,    delta=f"{low_m} machines")
    k4.metric("⏱ Avg Op. Hours", avg_hrs)

    # Machine detail on selection
    st.divider()
    st.markdown("**🔍 Machine Detail View**")
    sel_machine = st.selectbox(
        "Select machine to inspect",
        options=snapshot["machine_id"].tolist(),
        format_func=lambda x: f"{x} — {snapshot[snapshot['machine_id']==x]['machine_name'].values[0]}",
    )
    if sel_machine:
        row = snapshot[snapshot["machine_id"] == sel_machine].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Machine Type", row["machine_type"])
        c1.metric("Location", row["location"])
        c2.metric("Risk Level", row["risk_level"])
        c2.metric("Last Failure", row["failure_type"])
        c3.metric("Operating Hours", f"{int(row['operating_hours'])}h")
        c3.metric("Vibration", f"{row['vibration_mms']} mm/s")

        # Trend chart for selected machine
        machine_history = df_all[df_all["machine_id"] == sel_machine].sort_values("timestamp")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=machine_history["timestamp"], y=machine_history["vibration_mms"],
            name="Vibration (mm/s)", line=dict(color="#6366f1", width=2), fill="tozeroy",
            fillcolor="rgba(99,102,241,0.15)",
        ))
        fig2.add_trace(go.Scatter(
            x=machine_history["timestamp"], y=machine_history["torque_nm"],
            name="Torque (Nm)", line=dict(color="#22d3ee", width=2), yaxis="y2",
        ))
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.2)",
            height=220, margin=dict(l=10, r=10, t=30, b=10),
            font=dict(color="white"), title="Sensor Trend",
            yaxis2=dict(overlaying="y", side="right", showgrid=False),
            legend=dict(bgcolor="rgba(0,0,0,0.3)"),
        )
        st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: AI QUERY (RAG)
# ══════════════════════════════════════════════════════════════════════════════
elif "AI Query" in page or "RAG" in page:
    st.markdown('<div class="section-header">🤖 AI Maintenance Intelligence (RAG)</div>', unsafe_allow_html=True)

    lang = st.session_state.language
    placeholder_q = {
        "English": "e.g. What is the failure risk for CNC-Alpha? Should I shut down M009?",
        "Hindi":   "जैसे: CNC-Alpha के लिए विफलता का जोखिम क्या है? क्या M009 बंद करना चाहिए?",
    }[lang]

    # Voice input section
    with st.expander("🎙️ Voice Input (Whisper)", expanded=False):
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            audio_file = st.file_uploader(
                "Upload audio file (.wav / .mp3 / .m4a)",
                type=["wav", "mp3", "m4a", "ogg"],
                help="Whisper will transcribe your spoken query offline."
            )
        with col_v2:
            if audio_file and st.button("🎤 Transcribe", type="secondary"):
                with st.spinner("Transcribing with Whisper..."):
                    try:
                        import whisper
                        model = whisper.load_model("base")
                        with tempfile.NamedTemporaryFile(
                            suffix=f".{audio_file.name.split('.')[-1]}",
                            delete=False
                        ) as tmp:
                            tmp.write(audio_file.getvalue())
                            tmp_path = tmp.name
                        result = model.transcribe(tmp_path)
                        st.session_state.voice_transcript = result["text"]
                        os.unlink(tmp_path)
                        st.success(f"✅ Transcribed: {result['text']}")
                    except Exception as e:
                        st.error(f"Whisper error: {e}. Ensure whisper is installed.")

    # Query input
    query_input = st.text_area(
        "💬 Enter your maintenance query:",
        value=st.session_state.voice_transcript,
        placeholder=placeholder_q,
        height=90,
    )

    col_q1, col_q2 = st.columns([2, 1])
    with col_q1:
        machine_filter = st.selectbox(
            "Focus on machine (optional):",
            options=["All Machines"] + snapshot["machine_id"].tolist(),
            format_func=lambda x: x if x == "All Machines" else
                f"{x} — {snapshot[snapshot['machine_id']==x]['machine_name'].values[0]}"
        )
    with col_q2:
        k_docs = st.slider("Retrieval depth (k)", 3, 10, 5)

    if st.button("🔍 Analyze & Predict", type="primary", use_container_width=True):
        if not query_input.strip():
            st.warning("Please enter a query.")
        elif not st.session_state.db_ingested:
            st.warning("Please load & embed logs first (sidebar).")
        else:
            machine_id = None if machine_filter == "All Machines" else machine_filter
            with st.spinner("🧠 Retrieving context and generating prediction..."):
                try:
                    from agents.rag_pipeline import query_rag
                    result = query_rag(
                        question=query_input,
                        machine_id=machine_id,
                        language=st.session_state.language,
                    )
                    st.session_state.last_prediction = result
                    st.session_state.last_query = query_input
                    st.session_state.last_machine_id = machine_id
                except Exception as e:
                    st.error(f"RAG error: {e}")
                    result = None

            if result:
                st.success("✅ Prediction Generated")

                # Main result cards
                r1, r2 = st.columns([3, 1])
                with r1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:0.85rem; color:#8892b0; margin-bottom:4px;">PREDICTION</div>
                        <div style="font-size:1.1rem; font-weight:700; color:#e0e0ff;">{result.get('prediction','—')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:0.85rem; color:#8892b0; margin-bottom:4px;">REASONING</div>
                        <div style="font-size:0.95rem; color:#b0b8cc;">{result.get('reason','—')}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with r2:
                    # Confidence gauge
                    conf_str = result.get("confidence", "0%")
                    conf_val = int("".join(filter(str.isdigit, conf_str)) or 0)
                    st.markdown(f"""
                    <div class="metric-card" style="text-align:center;">
                        <div style="font-size:0.8rem; color:#8892b0;">CONFIDENCE</div>
                        <div style="font-size:2rem; font-weight:800; color:#22d3ee;">{conf_str}</div>
                        <div class="conf-bar-wrap" style="margin-top:8px;">
                            <div class="conf-bar-fill" style="width:{conf_val}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    urgency = result.get("urgency", "Routine")
                    urgency_colors = {
                        "Immediate": "#ef5350", "Within 24h": "#ff9800",
                        "This Week": "#2196f3", "Routine": "#4caf50",
                    }
                    uc = next((v for k, v in urgency_colors.items() if k.lower() in urgency.lower()), "#6366f1")
                    st.markdown(f"""
                    <div class="metric-card" style="text-align:center; border-color:{uc}55;">
                        <div style="font-size:0.8rem; color:#8892b0;">URGENCY</div>
                        <div style="font-size:1rem; font-weight:700; color:{uc};">{urgency}</div>
                    </div>
                    """, unsafe_allow_html=True)

                # Recommended action
                if result.get("recommended_action"):
                    st.info(f"🔧 **Recommended Action:** {result['recommended_action']}")

                # Raw JSON
                with st.expander("📋 Raw JSON Response", expanded=False):
                    display_result = {k: v for k, v in result.items() if k != "source_docs"}
                    st.markdown(
                        f'<div class="json-output">{json.dumps(display_result, indent=2, ensure_ascii=False)}</div>',
                        unsafe_allow_html=True
                    )

                # Context docs used
                st.caption(f"📚 Context retrieved from {result.get('source_docs', 0)} documents in ChromaDB")

    # Feedback section
    if st.session_state.last_prediction:
        st.divider()
        st.markdown("**Was this prediction helpful?**")
        fc1, fc2, fc3 = st.columns([1, 1, 4])
        pred_key = f"feedback_{hash(str(st.session_state.last_prediction))}"

        with fc1:
            if st.button("👍 Helpful", key=f"pos_{pred_key}") and pred_key not in st.session_state.feedback_given:
                try:
                    from agents.feedback_loop import store_positive_feedback
                    fid = store_positive_feedback(
                        machine_id=st.session_state.last_machine_id or "General",
                        query=st.session_state.last_query or "",
                        prediction=str(st.session_state.last_prediction.get("prediction", "")),
                    )
                    st.session_state.feedback_given.add(pred_key)
                    st.success(f"✅ Thank you! Logged: {fid}")
                except Exception as e:
                    st.error(str(e))

        with fc2:
            if st.button("👎 Incorrect", key=f"neg_{pred_key}") and pred_key not in st.session_state.feedback_given:
                st.session_state[f"show_correction_{pred_key}"] = True

        if st.session_state.get(f"show_correction_{pred_key}"):
            correction = st.text_area("📝 What is the correct assessment?", key=f"corr_{pred_key}")
            if st.button("Submit Correction", key=f"sub_{pred_key}"):
                try:
                    from agents.feedback_loop import store_negative_feedback
                    fid = store_negative_feedback(
                        machine_id=st.session_state.last_machine_id or "General",
                        query=st.session_state.last_query or "",
                        original_prediction=str(st.session_state.last_prediction.get("prediction", "")),
                        user_correction=correction,
                    )
                    st.session_state.feedback_given.add(pred_key)
                    st.session_state[f"show_correction_{pred_key}"] = False
                    st.success(f"✅ Correction stored in ChromaDB: {fid}")
                except Exception as e:
                    st.error(str(e))


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RISK SCHEDULER
# ══════════════════════════════════════════════════════════════════════════════
elif "Scheduler" in page or "Risk" in page:
    st.markdown('<div class="section-header">📊 Risk-Based Maintenance Scheduler</div>', unsafe_allow_html=True)

    from agents.scheduler import get_maintenance_schedule, rank_machines

    ranked = rank_machines(df_all)
    schedule = get_maintenance_schedule(df_all)

    # Top chart
    fig_bar = px.bar(
        ranked, x="composite_score", y="machine_name", orientation="h",
        color="risk_level",
        color_discrete_map={"Low": "#4caf50", "Medium": "#ff9800", "High": "#ef5350"},
        labels={"composite_score": "Risk Score", "machine_name": "Machine"},
        text="composite_score",
    )
    fig_bar.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.2)",
        height=380, font=dict(color="white"),
        legend_title="Risk Level", margin=dict(l=10, r=20, t=30, b=10),
        xaxis=dict(range=[0, 105], gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Schedule table
    st.markdown("**Prioritized Maintenance Schedule**")
    for item in schedule:
        risk_badge = {
            "High":   '<span class="badge-high">🔴 HIGH</span>',
            "Medium": '<span class="badge-medium">🟡 MEDIUM</span>',
            "Low":    '<span class="badge-low">🟢 LOW</span>',
        }.get(item["risk_level"], "")

        st.markdown(f"""
        <div class="metric-card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span style="color:#6366f1; font-weight:700;">#{item['rank']}</span>
                    &nbsp;<strong style="color:#e0e0ff;">{item['machine_name']}</strong>
                    &nbsp;<span style="color:#8892b0; font-size:0.85rem;">({item['machine_id']})</span>
                </div>
                <div>{risk_badge}&nbsp;
                    <span style="color:#22d3ee; font-weight:700;">Score: {item['composite_score']}</span>
                </div>
            </div>
            <div style="margin-top:8px; font-size:0.85rem; color:#8892b0;">
                📍 {item['location']} &nbsp;|&nbsp; 🔧 {item['machine_type']}
                &nbsp;|&nbsp; ⏱ {item['operating_hours']}h &nbsp;|&nbsp;
                ⚠️ {item['failure_type']}
            </div>
            <div style="margin-top:6px; font-size:0.9rem; color:#ffd54f;">
                {item['priority']}: {item['recommended_action']}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: BUDGET OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════
elif "Budget" in page:
    st.markdown('<div class="section-header">💰 Budget Optimizer</div>', unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    with b1:
        budget = st.number_input(
            "💰 Total Maintenance Budget (₹)",
            min_value=10000, max_value=5000000,
            value=150000, step=10000,
            format="%d",
        )
    with b2:
        engineers = st.slider("👷 Available Engineers", 1, 10, 3)

    if st.button("🚀 Optimize Budget", type="primary", use_container_width=True):
        from agents.budget_optimizer import optimize_budget
        result = optimize_budget(df_all, budget, engineers)

        # KPIs
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Machines Selected",     result["total_machines_selected"])
        k2.metric("Total Cost (₹)",        f"₹{result['total_cost_inr']:,}")
        k3.metric("Budget Remaining (₹)",  f"₹{result['budget_remaining_inr']:,}")
        k4.metric("Downtime Saved",        f"{result['downtime_saved_hours']}h")

        st.metric("💡 Revenue Recovered (₹)", f"₹{result['revenue_recovered_inr']:,}",
                  delta=f"ROI: {round(result['revenue_recovered_inr']/max(result['total_cost_inr'],1)*100,1)}%")

        st.divider()
        st.markdown("**✅ Recommended Machine Repairs:**")
        for m in result["selected_machines"]:
            risk_c = {"High": "#ef5350", "Medium": "#ff9800", "Low": "#4caf50"}.get(m["risk_level"], "#6366f1")
            st.markdown(f"""
            <div class="wo-card">
                <div style="display:flex; justify-content:space-between;">
                    <div>
                        <strong style="color:#e0e0ff;">{m['machine_name']}</strong>
                        &nbsp;<span style="color:#8892b0;">({m['machine_id']})</span>
                    </div>
                    <div>
                        <span style="color:{risk_c}; font-weight:700;">{m['risk_level']} Risk</span>
                        &nbsp;|&nbsp;
                        <span style="color:#22d3ee;">Score: {m['composite_score']}</span>
                    </div>
                </div>
                <div style="margin-top:6px; font-size:0.85rem; color:#b0b8cc;">
                    💰 Repair: ₹{m['repair_cost_inr']:,} &nbsp;|&nbsp;
                    ⏱ Downtime saved: {m['downtime_saved_h']}h &nbsp;|&nbsp;
                    📈 Revenue: ₹{m['revenue_saved_inr']:,}
                </div>
            </div>
            """, unsafe_allow_html=True)

        if result["unselected_machines"]:
            st.warning(f"⚠️ Machines deferring to next cycle: {', '.join(result['unselected_machines'])}")

        # Pie chart
        if result["selected_machines"]:
            fig_pie = px.pie(
                values=[m["repair_cost_inr"] for m in result["selected_machines"]],
                names=[m["machine_name"] for m in result["selected_machines"]],
                title="Budget Allocation by Machine",
                color_discrete_sequence=px.colors.sequential.Plasma,
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"), height=300,
            )
            st.plotly_chart(fig_pie, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: WORK ORDERS
# ══════════════════════════════════════════════════════════════════════════════
elif "Work Order" in page:
    st.markdown('<div class="section-header">📋 Work Order Generator</div>', unsafe_allow_html=True)

    from agents.work_order_generator import generate_work_order
    from agents.scheduler import rank_machines

    ranked = rank_machines(df_all)

    col_w1, col_w2 = st.columns([2, 1])
    with col_w1:
        sel_wo_machine = st.selectbox(
            "Select Machine for Work Order:",
            options=ranked["machine_id"].tolist(),
            format_func=lambda x: (
                f"{x} — {ranked[ranked['machine_id']==x]['machine_name'].values[0]} "
                f"[{ranked[ranked['machine_id']==x]['risk_level'].values[0]}]"
            ),
        )
    with col_w2:
        auto_high = st.checkbox("Auto-generate for all HIGH risk machines", value=False)

    if st.button("📋 Generate Work Order", type="primary"):
        machines_to_process = []
        if auto_high:
            machines_to_process = ranked[ranked["risk_level"] == "High"]["machine_id"].tolist()
        else:
            machines_to_process = [sel_wo_machine]

        new_wos = []
        for mid in machines_to_process:
            row = ranked[ranked["machine_id"] == mid].iloc[0]
            wo = generate_work_order(
                machine_id=row["machine_id"],
                machine_name=row["machine_name"],
                machine_type=row["machine_type"],
                risk_level=row["risk_level"],
                failure_type=row["failure_type"],
                location=row["location"],
                language=st.session_state.language,
            )
            new_wos.append(wo)

        st.session_state.work_orders.extend(new_wos)
        st.success(f"✅ Generated {len(new_wos)} work order(s)")

    # Display all work orders
    if st.session_state.work_orders:
        st.divider()
        st.markdown(f"**📂 Total Work Orders: {len(st.session_state.work_orders)}**")
        for wo in reversed(st.session_state.work_orders):
            risk_c = {"High": "#ef5350", "Medium": "#ff9800", "Low": "#4caf50"}.get(wo["risk_level"], "#6366f1")
            with st.expander(f"📋 {wo['work_order_id']} — {wo['machine_name']} [{wo['risk_level']}]", expanded=False):
                cols = st.columns(2)
                with cols[0]:
                    st.write(f"**Machine:** {wo['machine_name']} ({wo['machine_id']})")
                    st.write(f"**Type:** {wo['machine_type']}")
                    st.write(f"**Location:** {wo['location']}")
                    st.write(f"**Failure Pattern:** {wo['failure_type']}")
                    st.write(f"**Urgency:** `{wo['urgency']}`")
                with cols[1]:
                    st.write(f"**Technician:** {wo['technician']}")
                    st.write(f"**Time Estimate:** {wo['time_estimate']}")
                    st.write(f"**Created:** {wo['created_at']}")
                    st.write(f"**Due By:** {wo['due_by']}")
                    st.write(f"**Status:** `{wo['status']}`")

                st.write("**🔧 Tools Required:**")
                st.info(wo['tools'])
                st.write("**⚠️ Safety Steps:**")
                for step in wo['safety_steps'].split('\n'):
                    if step.strip():
                        st.write(step)
                st.write("**📝 Notes:**")
                st.caption(wo['reference_notes'])

        if st.button("🗑️ Clear All Work Orders", type="secondary"):
            st.session_state.work_orders = []
            st.rerun()
    else:
        st.info("No work orders generated yet. Select a machine above and click 'Generate Work Order'.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: INVENTORY ALERTS
# ══════════════════════════════════════════════════════════════════════════════
elif "Inventory" in page:
    st.markdown('<div class="section-header">🔩 Spare Parts Inventory Alerts</div>', unsafe_allow_html=True)

    inv = df_inv.copy()
    inv["stock_pct"]    = (inv["current_stock"] / inv["minimum_threshold"] * 100).round(1)
    inv["status"]       = inv.apply(
        lambda r: "Critical" if r["current_stock"] == 0
        else "Low" if r["current_stock"] < r["minimum_threshold"]
        else "OK",
        axis=1,
    )
    inv["days_until_stockout"] = (inv["current_stock"] / inv["minimum_threshold"] * inv["lead_time_days"]).round(1)

    # Summary
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Parts", len(inv))
    k2.metric("🔴 Critical (Out)", len(inv[inv["status"] == "Critical"]))
    k3.metric("🟡 Low Stock", len(inv[inv["status"] == "Low"]))
    k4.metric("🟢 OK", len(inv[inv["status"] == "OK"]))

    # Critical alerts
    critical = inv[inv["status"] == "Critical"]
    low_stock = inv[inv["status"] == "Low"]

    if not critical.empty:
        st.markdown("### 🚨 OUT OF STOCK — Immediate Reorder Required")
        for _, p in critical.iterrows():
            st.markdown(f"""
            <div class="alert-critical">
                ⛔ <strong>{p['part_name']}</strong> ({p['part_id']}) — 
                ZERO STOCK | Compatible: {p['compatible_machines']} |
                Supplier: {p['supplier']} | Lead time: {p['lead_time_days']} days |
                Reorder Qty: {p['reorder_quantity']} × ₹{p['unit_cost_inr']} =
                ₹{p['reorder_quantity'] * p['unit_cost_inr']:,}
            </div>
            """, unsafe_allow_html=True)

    if not low_stock.empty:
        st.markdown("### ⚠️ LOW STOCK — Reorder Soon")
        for _, p in low_stock.iterrows():
            st.markdown(f"""
            <div class="alert-warning">
                ⚠️ <strong>{p['part_name']}</strong> ({p['part_id']}) — 
                Stock: {p['current_stock']} / Min: {p['minimum_threshold']} |
                Compatible: {p['compatible_machines'][:50]}... |
                Supplier: {p['supplier']} | Lead: {p['lead_time_days']}d
            </div>
            """, unsafe_allow_html=True)

    if critical.empty and low_stock.empty:
        st.success("✅ All inventory levels are healthy.")

    # Full inventory table
    st.divider()
    st.markdown("**Full Inventory**")
    display_inv = inv[["part_id", "part_name", "part_category", "current_stock",
                        "minimum_threshold", "stock_pct", "status",
                        "unit_cost_inr", "supplier", "lead_time_days"]].copy()
    display_inv.columns = ["Part ID", "Name", "Category", "Stock", "Min Threshold",
                            "Stock %", "Status", "Unit Cost ₹", "Supplier", "Lead Days"]

    def color_status(val):
        cmap = {"Critical": "background-color:rgba(239,83,80,0.25); color:#ef5350",
                "Low":      "background-color:rgba(255,152,0,0.25); color:#ff9800",
                "OK":       "background-color:rgba(76,175,80,0.25); color:#4caf50"}
        return cmap.get(val, "")

    styled = display_inv.style.applymap(color_status, subset=["Status"])
    st.dataframe(styled, use_container_width=True, height=400)

    # Stock level chart
    fig_inv = px.bar(
        inv.sort_values("stock_pct"),
        x="part_name", y="stock_pct",
        color="status",
        color_discrete_map={"Critical": "#ef5350", "Low": "#ff9800", "OK": "#4caf50"},
        title="Part Stock Level vs Minimum Threshold (%)",
        labels={"stock_pct": "Stock %", "part_name": "Part"},
    )
    fig_inv.add_hline(y=100, line_dash="dash", line_color="white",
                      annotation_text="Minimum Threshold", annotation_font_color="white")
    fig_inv.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.2)",
        font=dict(color="white"), height=320, xaxis_tickangle=-45,
        margin=dict(l=10, r=10, t=40, b=80),
    )
    st.plotly_chart(fig_inv, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ENERGY & CARBON
# ══════════════════════════════════════════════════════════════════════════════
elif "Energy" in page or "Carbon" in page:
    st.markdown('<div class="section-header">⚡ Energy Waste & Carbon Impact Scorer</div>', unsafe_allow_html=True)

    from utils.energy_calculator import score_fleet_energy, ELECTRICITY_COST_INR_PER_KWH, INDIA_GRID_EMISSION_FACTOR

    energy_df = score_fleet_energy(snapshot)

    # Summary KPIs
    total_kwh = energy_df["kwh_wasted"].sum()
    total_co2 = energy_df["co2_kg"].sum()
    total_cost = energy_df["cost_inr"].sum()

    k1, k2, k3 = st.columns(3)
    k1.metric("⚡ Total kWh Wasted / Day", f"{total_kwh:.1f} kWh")
    k2.metric("🌿 CO₂ Emission Risk / Day", f"{total_co2:.1f} kg")
    k3.metric("💸 Energy Cost Wasted / Day", f"₹{total_cost:,.0f}")

    st.caption(f"*Based on Indian grid emission factor: {INDIA_GRID_EMISSION_FACTOR} kg CO₂/kWh (CEA 2023) | Electricity: ₹{ELECTRICITY_COST_INR_PER_KWH}/kWh*")

    # Gauge chart - CO₂
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=total_co2,
        title={"text": "Daily CO₂ Emission Risk (kg)", "font": {"color": "white"}},
        delta={"reference": 30, "increasing": {"color": "#ef5350"}, "decreasing": {"color": "#4caf50"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "white"},
            "bar":  {"color": "#6366f1"},
            "steps": [
                {"range": [0, 30], "color": "rgba(76, 175, 80, 0.25)"},
                {"range": [30, 60], "color": "rgba(255, 152, 0, 0.25)"},
                {"range": [60, 100], "color": "rgba(239, 83, 80, 0.25)"},
            ],
            "threshold": {"line": {"color": "#ef5350", "width": 3}, "value": 60},
        },
    ))
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"), height=280,
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Per-machine bar
    merged = energy_df.merge(snapshot[["machine_id", "machine_name"]], on="machine_id", how="left")
    fig_e = px.bar(
        merged.sort_values("kwh_wasted", ascending=False),
        x="machine_name", y="kwh_wasted",
        color="risk_level",
        color_discrete_map={"Low": "#4caf50", "Medium": "#ff9800", "High": "#ef5350"},
        title="kWh Wasted per Machine per Day",
        labels={"kwh_wasted": "kWh Wasted", "machine_name": "Machine"},
        text_auto=True,
    )
    fig_e.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.2)",
        font=dict(color="white"), height=300, xaxis_tickangle=-30,
        margin=dict(l=10, r=10, t=40, b=70),
    )
    st.plotly_chart(fig_e, use_container_width=True)

    # Detailed table
    display_e = merged[["machine_id", "machine_name", "risk_level", "kwh_wasted", "co2_kg", "cost_inr"]].copy()
    display_e.columns = ["Machine ID", "Name", "Risk", "kWh Wasted/Day", "CO₂ (kg/day)", "Cost Wasted/Day ₹"]
    st.dataframe(display_e, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SHIFT REPORT PDF
# ══════════════════════════════════════════════════════════════════════════════
elif "PDF" in page or "Shift" in page:
    st.markdown('<div class="section-header">📄 Shift Handover Report (PDF)</div>', unsafe_allow_html=True)

    from utils.pdf_generator import generate_shift_report
    from agents.scheduler import get_maintenance_schedule

    c1, c2 = st.columns(2)
    with c1:
        shift_name  = st.selectbox("Shift", ["Day Shift (6AM-2PM)", "Evening Shift (2PM-10PM)", "Night Shift (10PM-6AM)"])
        plant_name  = st.text_input("Plant Name", "Navomesh Manufacturing Plant")
    with c2:
        pending_input = st.text_area(
            "Pending Tasks for Next Shift (one per line):",
            "Lubricate M009 spindle bearings\nRecheck M012 temperature alarms\nOrder P001 cutting inserts",
        )

    inv = df_inv.copy()
    inv["status"] = inv.apply(
        lambda r: "Critical" if r["current_stock"] == 0
        else "Low" if r["current_stock"] < r["minimum_threshold"]
        else "OK",
        axis=1,
    )
    alerts = []
    for _, p in inv[inv["status"].isin(["Critical", "Low"])].iterrows():
        alerts.append({
            "type": f"Inventory {p['status']}",
            "message": f"{p['part_name']} — Stock: {p['current_stock']} (Min: {p['minimum_threshold']}) | Supplier: {p['supplier']}",
        })

    schedule = get_maintenance_schedule(df_all)
    for item in schedule[:3]:
        if item["risk_level"] == "High":
            alerts.append({
                "type": "Machine Risk Alert",
                "message": f"{item['machine_name']} risk score {item['composite_score']}/100 — {item['recommended_action']}",
            })

    pending_tasks = [t.strip() for t in pending_input.splitlines() if t.strip()]

    if st.button("📥 Generate & Download PDF Report", type="primary", use_container_width=True):
        with st.spinner("Generating PDF..."):
            try:
                pdf_bytes = generate_shift_report(
                    machines_df=df_all,
                    alerts=alerts,
                    work_orders=st.session_state.work_orders,
                    pending_tasks=pending_tasks,
                    shift_name=shift_name,
                    plant_name=plant_name,
                )
                st.download_button(
                    label="⬇️ Download Shift Report PDF",
                    data=pdf_bytes,
                    file_name=f"shift_report_{shift_name.split()[0].lower()}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )
                st.success("✅ PDF generated successfully!")
            except Exception as e:
                st.error(f"PDF generation failed: {e}")

    st.divider()
    st.markdown("**Report Preview**")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.write(f"📋 Machines: {len(snapshot)}")
        st.write(f"🚨 Active Alerts: {len(alerts)}")
    with col_p2:
        st.write(f"📄 Work Orders: {len(st.session_state.work_orders)}")
        st.write(f"⏳ Pending Tasks: {len(pending_tasks)}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: FEEDBACK & LEARNING
# ══════════════════════════════════════════════════════════════════════════════
elif "Feedback" in page or "Learning" in page:
    st.markdown('<div class="section-header">🔄 Feedback & Self-Learning System</div>', unsafe_allow_html=True)

    from agents.feedback_loop import get_feedback_summary

    summary = get_feedback_summary()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Feedbacks", summary["total_feedbacks"])
    k2.metric("👍 Positive", summary["positive"])
    k3.metric("👎 Negative", summary["negative"])
    k4.metric("AI Accuracy", f"{summary['accuracy_pct']}%")

    # Accuracy gauge
    fig_acc = go.Figure(go.Indicator(
        mode="gauge+number",
        value=summary["accuracy_pct"],
        title={"text": "AI Prediction Accuracy (from Feedback)", "font": {"color": "white"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "white"},
            "bar":  {"color": "#22d3ee"},
            "steps": [
                {"range": [0, 50],  "color": "rgba(239, 83, 80, 0.25)"},
                {"range": [50, 75], "color": "rgba(255, 152, 0, 0.25)"},
                {"range": [75, 100],"color": "rgba(76, 175, 80, 0.25)"},
            ],
        },
        number={"suffix": "%", "font": {"color": "#22d3ee", "size": 36}},
    ))
    fig_acc.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"), height=280,
    )
    st.plotly_chart(fig_acc, use_container_width=True)

    st.divider()
    st.markdown("**Provide Manual Correction**")
    st.info("Use this to teach the system about specific machine conditions that the AI may have misclassified.")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        fb_machine = st.selectbox(
            "Machine:",
            options=snapshot["machine_id"].tolist(),
            format_func=lambda x: f"{x} — {snapshot[snapshot['machine_id']==x]['machine_name'].values[0]}",
        )
        fb_query = st.text_input("Original query posed to the AI:")
    with col_f2:
        fb_original = st.text_area("What the AI predicted:", height=80)
        fb_correct  = st.text_area("What the CORRECT assessment is:", height=80)

    if st.button("📚 Submit Correction to Learning System", type="primary"):
        if fb_correct.strip() and fb_query.strip():
            try:
                from agents.feedback_loop import store_negative_feedback
                fid = store_negative_feedback(
                    machine_id=fb_machine,
                    query=fb_query,
                    original_prediction=fb_original,
                    user_correction=fb_correct,
                )
                st.success(f"✅ Correction stored in ChromaDB: {fid}")
                st.info("This correction will be retrieved by future RAG queries for this machine.")
            except Exception as e:
                st.error(str(e))
        else:
            st.warning("Please fill in the query and correct assessment fields.")

    # Feedback log
    try:
        fb_log_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "feedback_log.csv")
        if os.path.exists(fb_log_path):
            st.divider()
            st.markdown("**Feedback History**")
            fb_df = pd.read_csv(fb_log_path)
            st.dataframe(fb_df, use_container_width=True, height=250)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center; margin-top:40px; padding:16px;
     border-top: 1px solid rgba(255,255,255,0.1); color:#4a5568; font-size:0.8rem;">
    🏭 GenAI Predictive Maintenance Agent &nbsp;|&nbsp;
    100% Offline &nbsp;|&nbsp; Powered by Ollama + LangChain + ChromaDB
</div>
""", unsafe_allow_html=True)
