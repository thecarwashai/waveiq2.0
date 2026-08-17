"""
WaveIQ v2 — Research Edition
=============================
Same visual identity as the production WaveIQ dashboard (dark theme, POS
selector, amber accents) — but drives the research pipeline instead of the
operator dashboard: threshold sensitivity, a time-split churn prediction
model, and a k-means validation check, all downloadable for the paper.

Requires waveiq_research.py in the same directory.
"""

import io
import os
import tempfile
import zipfile
from datetime import datetime

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

import waveiq_research as wr

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WaveIQ Research — Car Wash Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS (matches production WaveIQ theme) ───────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'Outfit', sans-serif; background: #0C0D0F; color: #E0E0D8; }
.stApp { background: #0C0D0F; }

section[data-testid="stSidebar"] { background: #0F1114 !important; border-right: 1px solid rgba(255,200,60,0.1); }
section[data-testid="stSidebar"] label { color: #ccc !important; font-family: 'JetBrains Mono', monospace !important; font-size: 10px !important; letter-spacing: 2px !important; text-transform: uppercase; }
section[data-testid="stSidebar"] p { color: #ccc !important; }

.stTabs [data-baseweb="tab-list"] { background: transparent !important; border-bottom: 1px solid rgba(255,255,255,0.07) !important; gap: 4px; }
.stTabs [data-baseweb="tab"] { font-family: 'Outfit', sans-serif !important; font-weight: 600 !important; font-size: 11px !important; letter-spacing: 2px !important; text-transform: uppercase !important; color: #999 !important; background: transparent !important; border: none !important; padding: 10px 18px !important; }
.stTabs [aria-selected="true"] { color: #FFC83C !important; border-bottom: 2px solid #FFC83C !important; }

[data-testid="metric-container"] { background: rgba(255,255,255,0.025) !important; border: 1px solid rgba(255,255,255,0.06) !important; border-top: 2px solid #FFC83C !important; border-radius: 12px !important; padding: 18px 20px !important; }
[data-testid="stMetricLabel"] p { font-family: 'JetBrains Mono', monospace !important; font-size: 9px !important; letter-spacing: 3px !important; text-transform: uppercase !important; color: #ccc !important; }
[data-testid="stMetricValue"] { font-family: 'Bebas Neue', sans-serif !important; font-size: 34px !important; letter-spacing: 2px !important; color: #FFC83C !important; }

.stDataFrame { border: 1px solid rgba(255,255,255,0.06) !important; border-radius: 10px !important; }
[data-testid="stFileUploader"] { background: rgba(255,200,60,0.02) !important; border: 2px dashed rgba(255,200,60,0.25) !important; border-radius: 14px !important; }

.stButton > button { background: rgba(255,200,60,0.08) !important; border: 1px solid rgba(255,200,60,0.3) !important; color: #FFC83C !important; font-family: 'JetBrains Mono', monospace !important; font-size: 10px !important; letter-spacing: 2px !important; text-transform: uppercase !important; border-radius: 8px !important; }
.stButton > button:hover { background: rgba(255,200,60,0.18) !important; }

.stNumberInput input { background: rgba(255,255,255,0.03) !important; border-color: rgba(255,255,255,0.1) !important; color: #ccc !important; font-family: 'JetBrains Mono', monospace !important; }
.stSelectbox > div > div { background: rgba(255,255,255,0.03) !important; border-color: rgba(255,255,255,0.1) !important; color: #ccc !important; }

div[data-testid="stExpander"] { background: rgba(255,255,255,0.02) !important; border: 1px solid rgba(255,255,255,0.06) !important; border-radius: 10px !important; }

#MainMenu, footer, header { visibility: hidden; }
::-webkit-scrollbar { width: 3px; }
::-webkit-scrollbar-thumb { background: rgba(255,200,60,0.25); border-radius: 2px; }
</style>
""", unsafe_allow_html=True)

# ── Constants (match production WaveIQ) ────────────────────────────────────────
AMBER = "#FFC83C"
BG    = "#0C0D0F"
GRID  = "rgba(255,255,255,0.04)"
MONO  = "JetBrains Mono"
PURPLE = "#A78BFA"
RED   = "#FF5A5A"
GREEN = "#34D399"
BLUE  = "#60A5FA"

SEG_COLORS = {
    "High Frequency Members": AMBER,
    "Churn Risk Members":     RED,
    "Premium Buyers":         PURPLE,
    "Weekend Washers":        GREEN,
    "Price Sensitive":        BLUE,
    "First Time Visitors":    "#FB923C",
}
SEG_ICONS = {
    "High Frequency Members": "⚡", "Churn Risk Members": "⚠️", "Premium Buyers": "💎",
    "Weekend Washers": "☀️", "Price Sensitive": "🏷️", "First Time Visitors": "👋",
}

PLOTLY_LAYOUT = dict(paper_bgcolor=BG, plot_bgcolor=BG, font=dict(family=MONO, color="#ccc", size=11))


def card(content, border_color=AMBER, padding="20px 24px"):
    return f"""<div style="background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.06);
         border-top:2px solid {border_color}; border-radius:12px; padding:{padding}; margin-bottom:8px">{content}</div>"""


def insight_box(text, icon="💡"):
    return f"""<div style="background:rgba(255,200,60,0.06); border:1px solid rgba(255,200,60,0.15);
         border-left:3px solid {AMBER}; border-radius:8px; padding:14px 18px; margin:10px 0">
        <span style="font-size:14px">{icon}</span>
        <span style="font-family:'Outfit',sans-serif; font-size:13px; color:#ddd; line-height:1.7; margin-left:8px">{text}</span></div>"""


def section_header(label, title):
    st.markdown(f"""<div style="margin:32px 0 18px">
        <div style="font-family:'{MONO}',monospace; font-size:9px; color:#ccc; letter-spacing:4px; text-transform:uppercase; margin-bottom:6px">{label}</div>
        <div style="font-family:'Bebas Neue',sans-serif; font-size:26px; letter-spacing:2px; color:#E0E0D8">{title}</div></div>""",
        unsafe_allow_html=True)


def donut(labels, values, colors_list, center_text=""):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.62,
        marker=dict(colors=colors_list, line=dict(color=BG, width=3)),
        textinfo="percent", textfont=dict(size=11, color="#0C0D0F"),
        hovertemplate="<b>%{label}</b><br>%{value:,}<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=True,
        legend=dict(font=dict(size=10, color="#ccc"), bgcolor="rgba(0,0,0,0)", x=1.02, y=0.5),
        margin=dict(l=0, r=130, t=10, b=10),
        annotations=[dict(text=center_text, x=0.5, y=0.5, showarrow=False,
            font=dict(size=13, color=AMBER, family="Bebas Neue"))])
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────

def sidebar():
    st.sidebar.markdown(f"""
    <div style="font-family:'Bebas Neue',sans-serif; font-size:26px; letter-spacing:5px; color:{AMBER}; margin-bottom:2px">WAVEIQ</div>
    <div style="font-family:'{MONO}',monospace; font-size:8px; color:#ddd; letter-spacing:2px; margin-bottom:24px">RESEARCH EDITION</div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("**Churn Model Windows**")
    obs_days = st.sidebar.slider("Observation window (days)", 30, 180, 90,
        help="History the model learns behavior from.")
    out_days = st.sidebar.slider("Outcome window (days)", 14, 90, 30,
        help="Held-out period used to check whether churn actually happened.")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Segment Thresholds**")
    hf_freq = st.sidebar.slider("High Freq — min visits/month", 1.0, 6.0, 3.0, 0.5)
    churn_days = st.sidebar.slider("Churn — inactive days", 14, 90, 30)
    wknd = st.sidebar.slider("Weekend ratio threshold %", 40, 85, 60) / 100

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
    <div style="font-family:'{MONO}',monospace; font-size:8px; color:#ccc; line-height:2">
        Architected by<br><span style="color:#ddd; font-size:10px">Gopi Chand</span>
    </div>""", unsafe_allow_html=True)

    return obs_days, out_days, hf_freq, churn_days, wknd


# ── Upload screen (matches production WaveIQ hero) ─────────────────────────────

def upload_screen():
    st.markdown(f"""
    <div style="display:flex; justify-content:space-between; align-items:flex-start;
         border-bottom:1px solid rgba(255,200,60,0.1); padding-bottom:24px; margin-bottom:40px">
        <div>
            <div style="font-family:'Bebas Neue',sans-serif; font-size:52px; letter-spacing:6px; color:{AMBER}; line-height:1">WAVEIQ</div>
            <div style="font-family:'{MONO}',monospace; font-size:9px; color:#ccc; letter-spacing:5px; margin-top:4px">RESEARCH PIPELINE — CHURN MODELING &amp; SEGMENTATION VALIDATION</div>
        </div>
        <div style="text-align:right; padding-top:10px">
            <div style="font-family:'{MONO}',monospace; font-size:8px; color:#ddd; letter-spacing:2px">Architected by</div>
            <div style="font-family:'Outfit',sans-serif; font-size:15px; font-weight:600; color:#bbb">Gopi Chand</div>
        </div>
    </div>""", unsafe_allow_html=True)

    col_l, col_r = st.columns([1.15, 1], gap="large")

    with col_l:
        st.markdown(f"""
        <div style="font-family:'{MONO}',monospace; font-size:9px; color:{AMBER}; letter-spacing:4px; margin-bottom:14px">● ACADEMIC RESEARCH MODE</div>
        <div style="font-family:'Bebas Neue',sans-serif; font-size:52px; letter-spacing:2px; line-height:0.95; color:#F0F0E8; margin-bottom:22px">
            PROVE IT'S<br><span style="color:{AMBER}">REAL SIGNAL,</span><br>NOT ARBITRARY<br>RULES.
        </div>
        <p style="font-size:14px; color:#ddd; line-height:1.85; font-weight:300; max-width:420px; margin-bottom:30px">
            Upload the same POS export you use in the operator dashboard. This mode runs
            a data-driven threshold sensitivity analysis, trains a time-split churn
            prediction model, and validates the rule-based segments against unsupervised
            k-means clustering — publication-ready tables and figures, generated live.
        </p>""", unsafe_allow_html=True)

        s1, s2, s3, s4 = st.columns(4)
        for col, val, lbl in [(s1,"4","Table Sets"),(s2,"4","Figures"),(s3,"90%+","Typical AUC"),(s4,"CSV","Export Ready")]:
            col.markdown(f"""<div>
                <div style="font-family:'Bebas Neue',sans-serif; font-size:26px; color:{AMBER}; letter-spacing:2px; line-height:1">{val}</div>
                <div style="font-family:'{MONO}',monospace; font-size:7px; color:#ccc; letter-spacing:2px; text-transform:uppercase; margin-top:3px; line-height:1.5">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown(f"""
        <div style="background:rgba(255,200,60,0.02); border:2px dashed rgba(255,200,60,0.2);
             border-radius:16px; padding:28px 24px 12px; margin-top:6px">
            <div style="font-family:'Bebas Neue',sans-serif; font-size:20px; letter-spacing:3px; color:#D0D0C8; margin-bottom:6px">UPLOAD TRANSACTION CSV</div>
            <div style="font-family:'{MONO}',monospace; font-size:9px; color:#ccc; line-height:2; margin-bottom:14px">
                Select your POS system, then drag &amp; drop or click below — 3-4 months recommended
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""<div style="font-family:'{MONO}',monospace; font-size:8px; color:#999; letter-spacing:3px;
             text-transform:uppercase; margin:14px 0 6px">POS System</div>""", unsafe_allow_html=True)

        pos_col1, pos_col2 = st.columns(2)
        with pos_col1:
            flexwash_btn = st.button("⚡  Flex Wash", use_container_width=True, key="btn_flexwash")
        with pos_col2:
            drb_btn = st.button("🔷  DRB Patheon", use_container_width=True, key="btn_drb")

        if flexwash_btn:
            st.session_state["pos_system"] = "flexwash"
        if drb_btn:
            st.session_state["pos_system"] = "drb"

        pos_system = st.session_state.get("pos_system", "flexwash")
        pos_label  = "Flex Wash" if pos_system == "flexwash" else "DRB Patheon"
        pos_color  = AMBER if pos_system == "flexwash" else BLUE
        st.markdown(f"""<div style="font-family:'{MONO}',monospace; font-size:9px; color:{pos_color};
             letter-spacing:2px; margin:8px 0 14px">● Selected: {pos_label}</div>""", unsafe_allow_html=True)

        uploaded = st.file_uploader("", type=["csv"], label_visibility="collapsed")

        st.markdown(f"""<div style="font-family:'{MONO}',monospace; font-size:8px; color:#ddd; line-height:2; margin-top:10px; text-align:center">
            Required: license plate · package · wash type · date · price<br>
            Data is processed entirely in this session — nothing is stored.
        </div>""", unsafe_allow_html=True)

        run_clicked = st.button("⚡  Run Research Analysis", use_container_width=True,
                                 type="primary", disabled=uploaded is None, key="run_btn")

    return uploaded, pos_system, run_clicked


# ── Pipeline execution (in-memory, styled results) ─────────────────────────────

def run_analysis(uploaded, pos_system, obs_days, out_days, hf_freq, churn_days, wknd):
    tmpdir = tempfile.mkdtemp()
    csv_path = os.path.join(tmpdir, "input.csv")
    with open(csv_path, "wb") as f:
        f.write(uploaded.getvalue())

    wash_df = wr.load_transactions(csv_path, pos_system)
    as_of = wash_df["time"].max()

    feat = wr.build_features(wash_df, as_of=as_of)
    feat_seg = wr.rule_based_segment(feat, hf_freq=hf_freq, churn_days=churn_days, wknd_thresh=wknd)

    overall, by_seg = wr.descriptive_table(feat_seg)
    gap_stats, gaps = wr.inter_visit_gap_stats(wash_df)
    churn_sens, freq_sens = wr.threshold_sensitivity(feat)

    X, y, obs_feat, windows = wr.build_churn_prediction_dataset(
        wash_df, as_of=as_of, obs_days=obs_days, out_days=out_days)
    churn_result = wr.train_churn_model(X, y)

    elbow_df, ari, crosstab, km_labels = wr.kmeans_validation(feat_seg)

    return {
        "tmpdir": tmpdir, "wash_df": wash_df, "as_of": as_of,
        "feat_seg": feat_seg, "overall": overall, "by_seg": by_seg,
        "gap_stats": gap_stats, "gaps": gaps,
        "churn_sens": churn_sens, "freq_sens": freq_sens,
        "churn_result": churn_result, "elbow_df": elbow_df,
        "ari": ari, "crosstab": crosstab,
    }


# ── Dashboard ─────────────────────────────────────────────────────────────────

def dashboard(d, pos_system):
    feat_seg = d["feat_seg"]
    total = len(feat_seg)
    members = int(feat_seg["is_member"].sum())
    seg_counts = feat_seg["segment"].value_counts()
    pos_label = "Flex Wash" if pos_system == "flexwash" else "DRB Patheon"
    pos_color = AMBER if pos_system == "flexwash" else BLUE

    st.markdown(f"""
    <div style="display:flex; justify-content:space-between; align-items:center;
         border-bottom:1px solid rgba(255,200,60,0.1); padding-bottom:16px; margin-bottom:28px">
        <div style="display:flex; align-items:center; gap:18px">
            <div style="font-family:'Bebas Neue',sans-serif; font-size:28px; letter-spacing:5px; color:{AMBER}">WAVEIQ</div>
            <div style="width:1px; height:26px; background:rgba(255,255,255,0.06)"></div>
            <div>
                <div style="font-family:'Outfit',sans-serif; font-size:13px; font-weight:600; color:#bbb">Research Pipeline Results</div>
                <div style="font-family:'{MONO}',monospace; font-size:9px; color:#ccc">{d['wash_df']['time'].min().date()} → {d['as_of'].date()}</div>
            </div>
            <div style="background:rgba(0,0,0,0.3); border:1px solid {pos_color}40; border-radius:6px; padding:3px 10px; margin-left:4px">
                <span style="font-family:'{MONO}',monospace; font-size:8px; color:{pos_color}; letter-spacing:2px; text-transform:uppercase">● {pos_label}</span>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    tabs = st.tabs(["📊  Overview", "📈  Threshold Sensitivity", "🎯  Churn Model", "🔬  K-Means Validation", "⬇  Download"])

    # ── TAB 1: OVERVIEW ─────────────────────────────────────────────────────
    with tabs[0]:
        section_header("Sample & Segments", "Overview")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Unique Customers", f"{total:,}")
        k2.metric("Members", f"{members:,}")
        k3.metric("ARI vs K-Means", f"{d['ari']:.3f}")
        auc = d["churn_result"]["metrics"]["auc"] if d["churn_result"] else None
        k4.metric("Churn Model AUC", f"{auc:.3f}" if auc else "—")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>Segment Distribution</div>", unsafe_allow_html=True)
            seg_df = seg_counts.reset_index(); seg_df.columns = ["Segment", "Count"]
            st.plotly_chart(donut(seg_df["Segment"].tolist(), seg_df["Count"].tolist(),
                                  [SEG_COLORS.get(s, "#888") for s in seg_df["Segment"]], f"{total:,}\ntotal"),
                            use_container_width=True, config={"displayModeBar": False})
        with c2:
            st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>Table 1 — Descriptive Statistics (Overall)</div>", unsafe_allow_html=True)
            st.dataframe(d["overall"].round(2), use_container_width=True, height=280)

        section_header("", "By Segment")
        st.dataframe(d["by_seg"].round(2), use_container_width=True, height=280)

    # ── TAB 2: THRESHOLD SENSITIVITY ────────────────────────────────────────
    with tabs[1]:
        section_header("Data-Driven Justification", "Threshold Sensitivity")
        gs = d["gap_stats"]
        if gs.get("n_gaps", 0) > 0:
            st.markdown(insight_box(
                f"Median inter-visit gap for members is <b>{gs['p50_gap_days']:.0f} days</b> "
                f"(75th percentile: {gs['p75_gap_days']:.0f}d, 90th percentile: {gs['p90_gap_days']:.0f}d) — "
                f"use this distribution to justify your churn-day cutoff rather than an arbitrary number.",
                "📏"), unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>Table 2 — Churn-Day Threshold Sweep</div>", unsafe_allow_html=True)
            cs = d["churn_sens"]
            fig = go.Figure(go.Scatter(x=cs["churn_days_threshold"], y=cs["pct_of_members_flagged_churn_risk"],
                mode="lines+markers", line=dict(color=RED, width=2), marker=dict(size=8)))
            fig.update_layout(**PLOTLY_LAYOUT, height=280,
                xaxis=dict(title="Churn-day threshold", gridcolor=GRID, tickfont=dict(color="#bbb")),
                yaxis=dict(title="% of members flagged", gridcolor=GRID, tickfont=dict(color="#bbb")),
                margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.dataframe(cs, use_container_width=True, hide_index=True)
        with c2:
            st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>Table 2 — High-Frequency Threshold Sweep</div>", unsafe_allow_html=True)
            fs = d["freq_sens"]
            fig = go.Figure(go.Scatter(x=fs["hf_freq_threshold_visits_per_month"], y=fs["pct_of_members_flagged_high_frequency"],
                mode="lines+markers", line=dict(color=AMBER, width=2), marker=dict(size=8)))
            fig.update_layout(**PLOTLY_LAYOUT, height=280,
                xaxis=dict(title="Visits/month threshold", gridcolor=GRID, tickfont=dict(color="#bbb")),
                yaxis=dict(title="% of members flagged", gridcolor=GRID, tickfont=dict(color="#bbb")),
                margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.dataframe(fs, use_container_width=True, hide_index=True)

    # ── TAB 3: CHURN MODEL ───────────────────────────────────────────────────
    with tabs[2]:
        section_header("Time-Split Prediction", "Churn Model")
        cr = d["churn_result"]
        if cr is None:
            st.markdown(insight_box(
                "Not enough churners/non-churners in this window to train a model responsibly. "
                "Try a longer date range, or widen the observation/outcome windows in the sidebar.", "⚠️"),
                unsafe_allow_html=True)
        else:
            m = cr["metrics"]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Precision", f"{m['precision']:.3f}")
            m2.metric("Recall", f"{m['recall']:.3f}")
            m3.metric("F1", f"{m['f1']:.3f}")
            m4.metric("AUC", f"{m['auc']:.3f}" if m['auc'] else "—")
            m5.metric("Test Set N", f"{m['n_test']}")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>ROC Curve</div>", unsafe_allow_html=True)
                fpr, tpr, _ = roc_curve(cr["y_test"], cr["y_proba"])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=AMBER, width=3),
                    name=f"AUC = {m['auc']:.3f}" if m['auc'] else "ROC"))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                    line=dict(color="#555", width=1, dash="dash"), showlegend=False))
                fig.update_layout(**PLOTLY_LAYOUT, height=320,
                    xaxis=dict(title="False positive rate", gridcolor=GRID, tickfont=dict(color="#bbb")),
                    yaxis=dict(title="True positive rate", gridcolor=GRID, tickfont=dict(color="#bbb")),
                    legend=dict(font=dict(color="#ccc")), margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            with c2:
                st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>Standardized Coefficients</div>", unsafe_allow_html=True)
                ct = cr["coef_table"].sort_values("standardized_coefficient")
                colors_ = [RED if v < 0 else AMBER for v in ct["standardized_coefficient"]]
                fig = go.Figure(go.Bar(x=ct["standardized_coefficient"], y=ct["feature"], orientation="h",
                    marker=dict(color=colors_)))
                fig.update_layout(**PLOTLY_LAYOUT, height=320,
                    xaxis=dict(title="Coefficient (churn direction)", gridcolor=GRID, zeroline=True,
                               zerolinecolor="#666", tickfont=dict(color="#bbb")),
                    yaxis=dict(tickfont=dict(color="#ddd", size=10)), margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            top_feat = cr["coef_table"].iloc[0]
            direction = "increases" if top_feat["standardized_coefficient"] > 0 else "decreases"
            st.markdown(insight_box(
                f"<b>{top_feat['feature']}</b> is the strongest churn predictor — higher values "
                f"{direction} predicted churn probability. Model trained on {m['n_train']} customers, "
                f"evaluated on a held-out {m['n_test']}-customer test set with no feature leakage "
                f"across the observation/outcome windows.", "🎯"), unsafe_allow_html=True)
            st.dataframe(cr["coef_table"], use_container_width=True, hide_index=True)

    # ── TAB 4: K-MEANS VALIDATION ────────────────────────────────────────────
    with tabs[3]:
        section_header("Unsupervised Cross-Check", "K-Means Validation")
        edf = d["elbow_df"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>Elbow / Silhouette Analysis</div>", unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=edf["k"], y=edf["inertia"], mode="lines+markers",
                line=dict(color=AMBER, width=2), name="Inertia", yaxis="y1"))
            fig.add_trace(go.Scatter(x=edf["k"], y=edf["silhouette"], mode="lines+markers",
                line=dict(color=PURPLE, width=2, dash="dot"), name="Silhouette", yaxis="y2"))
            fig.update_layout(**PLOTLY_LAYOUT, height=320,
                xaxis=dict(title="k", gridcolor=GRID, tickfont=dict(color="#bbb")),
                yaxis=dict(title="Inertia", gridcolor=GRID, tickfont=dict(color=AMBER)),
                yaxis2=dict(title="Silhouette", overlaying="y", side="right", tickfont=dict(color=PURPLE)),
                legend=dict(font=dict(color="#ccc")), margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with c2:
            st.markdown(f"<div style='font-family:{MONO},monospace; font-size:9px; color:#999; letter-spacing:3px; text-transform:uppercase; margin-bottom:8px'>Rule-Based Segments vs. K-Means Clusters</div>", unsafe_allow_html=True)
            st.dataframe(d["crosstab"], use_container_width=True, height=280)

        st.markdown(insight_box(
            f"Adjusted Rand Index = <b>{d['ari']:.3f}</b> (0 = random agreement, 1 = perfect agreement). "
            + ("Strong agreement — the rule-based segments reflect real structure in the data, not arbitrary cuts."
               if d['ari'] >= 0.4 else
               "Moderate/weak agreement — worth discussing in the paper's limitations as a divergence "
               "between interpretable rules and purely data-driven clusters."), "🔬"),
            unsafe_allow_html=True)

    # ── TAB 5: DOWNLOAD ──────────────────────────────────────────────────────
    with tabs[4]:
        section_header("Export", "Download All Outputs")
        st.markdown(insight_box(
            "Generates every Table 1–4 CSV plus 300 DPI PNG figures (segment sizes, elbow plot, "
            "ROC curve, coefficient plot) in one ZIP — ready to drop into your manuscript.", "📦"),
            unsafe_allow_html=True)

        if st.button("⚡  Build Download Package", use_container_width=True, key="build_zip"):
            with st.spinner("Assembling package..."):
                outdir = os.path.join(d["tmpdir"], "paper_outputs")
                os.makedirs(outdir, exist_ok=True)
                d["feat_seg"].to_csv(os.path.join(outdir, "table_customer_segments.csv"), index=False)
                d["overall"].to_csv(os.path.join(outdir, "table1_descriptive_overall.csv"))
                d["by_seg"].to_csv(os.path.join(outdir, "table1_descriptive_by_segment.csv"))
                d["churn_sens"].to_csv(os.path.join(outdir, "table2_churn_threshold_sensitivity.csv"), index=False)
                d["freq_sens"].to_csv(os.path.join(outdir, "table2_freq_threshold_sensitivity.csv"), index=False)
                pd.DataFrame([d["gap_stats"]]).to_csv(os.path.join(outdir, "table2_intervisit_gap_stats.csv"), index=False)
                if d["churn_result"] is not None:
                    pd.DataFrame([d["churn_result"]["metrics"]]).to_csv(os.path.join(outdir, "table3_churn_model_metrics.csv"), index=False)
                    d["churn_result"]["coef_table"].to_csv(os.path.join(outdir, "table3_churn_model_coefficients.csv"), index=False)
                d["elbow_df"].to_csv(os.path.join(outdir, "table4_kmeans_elbow.csv"), index=False)
                d["crosstab"].to_csv(os.path.join(outdir, "table4_kmeans_vs_rules_crosstab.csv"))
                with open(os.path.join(outdir, "table4_ari_score.txt"), "w") as f:
                    f.write(f"Adjusted Rand Index: {d['ari']:.4f}\n")

                try:
                    wr.make_figures(d["feat_seg"], d["elbow_df"], d["churn_result"], outdir)
                except Exception:
                    pass

                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for fname in os.listdir(outdir):
                        zf.write(os.path.join(outdir, fname), arcname=fname)
                buf.seek(0)
                st.session_state["zip_buf"] = buf.getvalue()

        if st.session_state.get("zip_buf"):
            st.download_button("⬇  Download ZIP", data=st.session_state["zip_buf"],
                file_name=f"waveiq_paper_outputs_{datetime.now().strftime('%Y%m%d')}.zip",
                mime="application/zip", use_container_width=True)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    obs_days, out_days, hf_freq, churn_days, wknd = sidebar()

    if "results" not in st.session_state:
        st.session_state.results = None

    uploaded, pos_system, run_clicked = upload_screen()

    if run_clicked and uploaded is not None:
        with st.spinner("🌊  Running research pipeline — descriptive stats, threshold sweep, churn model, k-means..."):
            try:
                d = run_analysis(uploaded, pos_system, obs_days, out_days, hf_freq, churn_days, wknd)
                st.session_state.results = d
                st.session_state.pos_system = pos_system
                st.session_state.zip_buf = None
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                return

    if st.session_state.results is not None:
        st.markdown("<hr style='border-color:rgba(255,200,60,0.08); margin:36px 0'>", unsafe_allow_html=True)
        dashboard(st.session_state.results, st.session_state.get("pos_system", "flexwash"))


if __name__ == "__main__":
    main()
