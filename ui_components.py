"""Executive PropTech UI theme, animated KPI counters, pulse badges, Plotly styling, and Live Data Studio."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

PROPTECH_PALETTE = [
    "#4F46E5",  # Electric Indigo
    "#10B981",  # Emerald Green
    "#06B6D4",  # Cyan
    "#F59E0B",  # Amber
    "#0F172A",  # Deep Slate
    "#8B5CF6",  # Violet
    "#EC4899",  # Rose
]

NAV_SECTIONS: Dict[str, List[str]] = {
    "Overview & Data": [
        "1. Home Dashboard",
        "2. Dataset Explorer",
        "3. Data Preprocessing",
        "4. Exploratory Data Analysis",
    ],
    "Modeling & Optimization": [
        "5. Price Prediction",
        "6. ML Model Comparison",
        "7. Model Evaluation",
        "8. Clustering & PCA",
        "9. Hyperparameter Tuning",
        "10. Ensemble Learning",
    ],
    "Trust, Labs & Reports": [
        "11. Explainable AI",
        "12. AI Ethics & Fairness",
        "13. ML Practical Laboratory",
        "14. Reports & History",
    ],
    "Info": [
        "15. About Project",
    ],
}


def inject_executive_css() -> None:
    """Inject global Executive PropTech / Fintech CSS, animations, and hover physics."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

/* Main light-mode canvas */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%);
    color: #0F172A;
}

[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.85);
    backdrop-filter: blur(8px);
}

/* Deep slate sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #111C33 100%);
    border-right: 1px solid #1E293B;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.sidebar-brand {
    background: linear-gradient(135deg, rgba(79,70,229,0.25), rgba(16,185,129,0.16));
    border: 1px solid rgba(148,163,184,0.22);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 14px;
}

.sidebar-brand-title {
    font-size: 1.08rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    margin: 0;
}

.sidebar-brand-sub {
    font-size: 0.76rem;
    color: #94A3B8 !important;
    margin: 2px 0 0 0;
}

.nav-section-header {
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748B !important;
    margin: 14px 0 6px 4px;
}

/* Sidebar navigation pill buttons */
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left;
    justify-content: flex-start;
    border-radius: 10px;
    padding: 0.42rem 0.78rem;
    font-size: 0.84rem;
    font-weight: 500;
    margin-bottom: 2px;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid transparent;
    color: #CBD5E1;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.09);
    border-color: rgba(148, 163, 184, 0.25);
    color: #FFFFFF;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #4F46E5 0%, #4338CA 100%);
    border: 1px solid rgba(129, 140, 248, 0.55);
    color: #FFFFFF;
    font-weight: 600;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.38);
}

/* Glassmorphic cards & chart hover physics */
.glass-card {
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    margin-bottom: 14px;
}

.glass-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 30px rgba(15, 23, 42, 0.08);
    border-color: #CBD5E1;
}

div[data-testid="stPlotlyChart"] {
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(10px);
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 10px 12px 4px 12px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
}

div[data-testid="stPlotlyChart"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 28px rgba(15, 23, 42, 0.08);
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(125deg, #0F172A 0%, #1E1B4B 60%, #312E81 100%);
    border-radius: 20px;
    padding: 26px 30px;
    color: #FFFFFF;
    border: 1px solid rgba(129, 140, 248, 0.25);
    box-shadow: 0 14px 34px rgba(15, 23, 42, 0.14);
    margin-bottom: 18px;
}

.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 6px 0 6px 0;
    letter-spacing: -0.02em;
    color: #FFFFFF;
}

.hero-sub {
    color: #CBD5E1;
    font-size: 0.94rem;
    margin: 0;
}

/* Pulsing green status dot */
@keyframes pulseDot {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.75); transform: scale(1); }
    70% { box-shadow: 0 0 0 9px rgba(16, 185, 129, 0); transform: scale(1.08); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); transform: scale(1); }
}

.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.42);
    color: #34D399;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}

.live-pill-light {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #065F46;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}

.pulse-dot {
    width: 9px;
    height: 9px;
    background-color: #10B981;
    border-radius: 50%;
    display: inline-block;
    animation: pulseDot 1.8s infinite;
}

/* Pipeline stepper */
.stepper-wrap {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin: 10px 0 18px 0;
}

.step-pill {
    flex: 1;
    min-width: 130px;
    background: rgba(255,255,255,0.92);
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 600;
    color: #334155;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
}

.step-pill.active {
    border-color: #4F46E5;
    background: #EEF2FF;
    color: #3730A3;
}

.step-pill.done {
    border-color: #A7F3D0;
    background: #ECFDF5;
    color: #065F46;
}

/* Primary Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%);
    border: none;
    border-radius: 10px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(79, 70, 229, 0.3);
}

.badge-indigo {
    display: inline-block;
    background: #EEF2FF;
    color: #4F46E5;
    border: 1px solid #C7D2FE;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 0.76rem;
    font-weight: 600;
}

.badge-emerald {
    display: inline-block;
    background: #ECFDF5;
    color: #059669;
    border: 1px solid #A7F3D0;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 0.76rem;
    font-weight: 600;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_animated_kpi_row(cards: List[Dict[str, Any]], height: int = 136) -> None:
    """Render glassmorphic KPI cards with smooth JS count-up animations and hover physics."""
    card_html = []
    for idx, c in enumerate(cards):
        value = float(c.get("value", 0))
        decimals = int(c.get("decimals", 0))
        prefix = str(c.get("prefix", ""))
        suffix = str(c.get("suffix", ""))
        label = str(c.get("label", ""))
        delta = str(c.get("delta", ""))
        accent = str(c.get("accent", "#4F46E5"))
        card_html.append(
            f"""
            <div class="kpi-card">
              <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-dot" style="background:{accent};"></span>
              </div>
              <div class="kpi-value" id="kpi-{idx}"
                   data-target="{value}" data-decimals="{decimals}"
                   data-prefix="{prefix}" data-suffix="{suffix}">0</div>
              <div class="kpi-delta" style="color:{accent};">{delta}</div>
            </div>
            """
        )

    html = f"""
<!DOCTYPE html>
<html>
<head>
<style>
  * {{ box-sizing: border-box; font-family: 'Inter', 'Segoe UI', sans-serif; }}
  body {{ margin: 0; padding: 4px 2px 8px 2px; background: transparent; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat({len(cards)}, minmax(0, 1fr));
    gap: 14px;
  }}
  .kpi-card {{
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(10px);
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
  }}
  .kpi-card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 12px 26px rgba(15, 23, 42, 0.09);
    border-color: #CBD5E1;
  }}
  .kpi-top {{ display: flex; justify-content: space-between; align-items: center; }}
  .kpi-label {{ font-size: 12px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-dot {{ width: 9px; height: 9px; border-radius: 50%; }}
  .kpi-value {{ font-size: 26px; font-weight: 800; color: #0F172A; margin: 6px 0 4px 0; letter-spacing: -0.02em; }}
  .kpi-delta {{ font-size: 12px; font-weight: 600; }}
</style>
</head>
<body>
  <div class="kpi-grid">{''.join(card_html)}</div>
  <script>
    const els = document.querySelectorAll('.kpi-value');
    const duration = 680;
    els.forEach((el) => {{
      const target = parseFloat(el.dataset.target);
      const decimals = parseInt(el.dataset.decimals, 10);
      const prefix = el.dataset.prefix || '';
      const suffix = el.dataset.suffix || '';
      const start = performance.now();
      function step(now) {{
        const p = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - p, 3);
        const cur = target * eased;
        const formatted = decimals > 0
          ? cur.toLocaleString('en-IN', {{ minimumFractionDigits: decimals, maximumFractionDigits: decimals }})
          : Math.round(cur).toLocaleString('en-IN');
        el.textContent = prefix + formatted + suffix;
        if (p < 1) requestAnimationFrame(step);
      }}
      requestAnimationFrame(step);
    }});
  </script>
</body>
</html>
"""
    components.html(html, height=height)


def render_pipeline_stepper(active_step: str) -> None:
    """Render live pipeline stepper bar with pulsing status dot."""
    steps = [
        ("1. Data Ready", "data"),
        ("2. Preprocessed", "prep"),
        ("3. Models Trained", "train"),
        ("4. Tuned / XAI", "tune"),
        ("5. Live Prediction", "predict"),
    ]
    order = [k for _, k in steps]
    active_idx = order.index(active_step) if active_step in order else 2

    pills = []
    for idx, (label, key) in enumerate(steps):
        if idx < active_idx:
            cls = "done"
            icon = "✓"
        elif idx == active_idx:
            cls = "active"
            icon = "<span class='pulse-dot'></span>"
        else:
            cls = ""
            icon = "•"
        pills.append(f"<div class='step-pill {cls}'><span>{label}</span>{icon}</div>")
    st.markdown(f"<div class='stepper-wrap'>{''.join(pills)}</div>", unsafe_allow_html=True)


def style_plotly_fig(fig: go.Figure, title: Optional[str] = None, height: int = 420) -> go.Figure:
    """Apply smooth chart transitions and Executive PropTech styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A", family="Inter, sans-serif")) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=24, r=24, t=54 if title else 28, b=30),
        transition={"duration": 500, "easing": "cubic-in-out"},
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False, linecolor="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False, linecolor="#CBD5E1")
    return fig


def render_sidebar_navigation(active_model: str, n_records: int, n_features: int) -> str:
    """Render collapsible deep-slate sidebar grouped into 4 sections + Studio launcher."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="sidebar-brand-title">🏙️ PropVal AI</div>
              <div class="sidebar-brand-sub">Executive Real Estate ML Workbench</div>
              <div style="margin-top:10px;">
                <span class="live-pill"><span class="pulse-dot"></span> {active_model}</span>
              </div>
              <div style="margin-top:8px;font-size:0.74rem;color:#94A3B8;">
                {n_records:,} Records &nbsp;•&nbsp; {n_features} Features
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Toggle for Module 16: Live Data & Feature Studio
        studio_open = st.session_state.get("studio_open", False)
        btn_label = "✖ Close Data & Feature Studio" if studio_open else "⚡ Live Data & Feature Studio"
        if st.button(btn_label, use_container_width=True, type="primary" if not studio_open else "secondary"):
            st.session_state["studio_open"] = not studio_open
            st.rerun()

        if "nav_module" not in st.session_state:
            st.session_state["nav_module"] = "1. Home Dashboard"

        current_mod = st.session_state["nav_module"]
        for section_name, modules in NAV_SECTIONS.items():
            st.markdown(
                f"<div class='nav-section-header'>{section_name}</div>",
                unsafe_allow_html=True,
            )
            for mod_name in modules:
                is_active = current_mod == mod_name
                if st.button(
                    mod_name,
                    key=f"nav_btn_{mod_name}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state["nav_module"] = mod_name
                    st.rerun()

        st.markdown("---")
        st.caption("v2.0 • Executive PropTech • Auto-Sync Session State")
        return st.session_state["nav_module"]
