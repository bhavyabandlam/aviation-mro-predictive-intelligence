"""AEROCORE OS design tokens and scoped Streamlit presentation styles."""

from __future__ import annotations

import streamlit as st

MAIN_BG = "#080F1C"
SIDEBAR_BG = "#0C1728"
ELEVATED_BG = "#111F33"
SECONDARY_SURFACE = "#16263B"
CYAN = "#20C5D8"
BLUE = "#4B8DFF"
VIOLET = "#9578E8"
WARNING = "#E7AE62"
SUCCESS = "#32C59B"
PRIMARY_TEXT = "#F1F5FA"
SECONDARY_TEXT = "#91A2B8"
BORDER = "#26384D"

# Existing public names retained for dashboard modules that import these tokens.
ELECTRIC_BLUE = BLUE
AMBER = WARNING
WARNING_AMBER = WARNING
SUCCESS_TEAL = SUCCESS
PRIMARY_CYAN = CYAN
SKY_BLUE = CYAN
VIOLET_LEGACY = VIOLET
AMBER_LEGACY = WARNING
TEXT_MAIN = PRIMARY_TEXT
TEXT_MUTED = SECONDARY_TEXT
PANEL_BG = ELEVATED_BG
SECONDARY_TEXT_LEGACY = SECONDARY_TEXT

_CSS = f"""
<style>
:root {{
  color-scheme: dark;
  --aero-bg: {MAIN_BG};
  --aero-sidebar: {SIDEBAR_BG};
  --aero-surface: {ELEVATED_BG};
  --aero-surface-raised: {SECONDARY_SURFACE};
  --aero-cyan: {CYAN};
  --aero-blue: {BLUE};
  --aero-violet: {VIOLET};
  --aero-amber: {WARNING};
  --aero-green: {SUCCESS};
  --aero-text: {PRIMARY_TEXT};
  --aero-muted: {SECONDARY_TEXT};
  --aero-border: {BORDER};
}}

.aero-brand {{
  display: flex; align-items: center; gap: 0.72rem;
  padding: 0.15rem 0.1rem 1rem; margin-bottom: 0.35rem;
  border-bottom: 1px solid {BORDER};
}}
.aero-brand-mark {{
  display: grid; place-items: center; flex: 0 0 2.45rem; height: 2.45rem;
  border: 1px solid rgba(32, 197, 216, 0.38); border-radius: 0.65rem;
  color: {CYAN}; font-size: 0.78rem; font-weight: 800; letter-spacing: 0.06em;
  background: {ELEVATED_BG};
}}
.aero-brand-title {{
  color: {PRIMARY_TEXT}; font-size: 0.88rem; font-weight: 800;
  letter-spacing: 0.1em; line-height: 1.25;
}}
.aero-brand-sub {{
  color: {SECONDARY_TEXT}; font-size: 0.69rem; margin-top: 0.18rem; line-height: 1.35;
}}
.aero-nav-group {{
  margin: 0.95rem 0 0.32rem; color: {SECONDARY_TEXT};
  font-size: 0.62rem; font-weight: 750; letter-spacing: 0.14em;
  text-transform: uppercase;
}}
.aero-sidebar-status {{
  margin-top: 0.85rem; padding: 0.8rem 0.15rem 0;
  border-top: 1px solid {BORDER}; color: {SECONDARY_TEXT};
  font-size: 0.68rem; line-height: 1.45;
}}

.aero-topbar {{
  display: flex; align-items: center; justify-content: space-between;
  gap: 0.8rem; min-height: 2.65rem; margin: 0 0 1.1rem;
  padding: 0.48rem 0.78rem; border: 1px solid {BORDER}; border-radius: 0.55rem;
  background: {SIDEBAR_BG}; color: {SECONDARY_TEXT}; font-size: 0.67rem;
}}
.aero-topbar-brand {{
  color: {PRIMARY_TEXT}; font-size: 0.68rem; font-weight: 800;
  letter-spacing: 0.12em; white-space: nowrap;
}}
.aero-topbar-meta {{
  display: flex; align-items: center; justify-content: flex-end;
  gap: 0.45rem 1.15rem; flex-wrap: wrap;
}}
.aero-topbar-item {{ white-space: nowrap; }}
.aero-status-dot {{
  display: inline-block; width: 0.42rem; height: 0.42rem; margin-right: 0.38rem;
  border-radius: 50%; background: {SUCCESS}; vertical-align: 0.03rem;
}}

.aero-page-eyebrow {{
  margin: 0 0 0.38rem; color: {CYAN}; font-size: 0.64rem;
  font-weight: 750; letter-spacing: 0.13em; text-transform: uppercase;
}}
.aero-page-header {{
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 1.1rem; margin-bottom: 0.95rem;
}}
.aero-page-header-copy {{ min-width: 0; }}
.aero-page-header-copy p {{ margin: 0.3rem 0 0; color: {SECONDARY_TEXT}; font-size: 0.88rem; }}
.aero-page-header-sources {{
  display: flex; justify-content: flex-end; gap: 0.45rem;
  flex-wrap: wrap; padding-top: 0.1rem;
}}
.aero-source-badge {{
  display: inline-flex; align-items: center; gap: 0.38rem;
  max-width: 100%; padding: 0.3rem 0.62rem; border: 1px solid {BORDER};
  border-radius: 999px; background: {ELEVATED_BG};
  color: {PRIMARY_TEXT}; font-size: 0.68rem; font-weight: 700;
  line-height: 1.35;
}}
.aero-source-badge small {{ color: {SECONDARY_TEXT}; font-size: 0.64rem; font-weight: 500; }}
.aero-source-badge > span {{ white-space: nowrap; }}
.aero-source-badge small {{ white-space: normal; }}
.aero-source-badge.nasa {{ border-color: rgba(75, 141, 255, 0.38); }}
.aero-source-badge.synthetic_mro,
.aero-source-badge.synthetic_fin {{ border-color: rgba(50, 197, 155, 0.34); }}
.aero-source-badge.mixed {{ border-color: rgba(149, 120, 232, 0.4); }}
.aero-provenance-notice {{
  margin: 0.5rem 0 1.2rem; padding: 0.68rem 0.85rem;
  border: 1px solid rgba(32, 197, 216, 0.22); border-left: 2px solid {CYAN};
  border-radius: 0.55rem; background: rgba(17, 31, 51, 0.72);
  color: {SECONDARY_TEXT}; font-size: 0.72rem; line-height: 1.5;
}}
.aero-provenance-notice strong {{ color: {PRIMARY_TEXT}; font-weight: 700; }}

.aero-kpi-card {{
  position: relative; min-height: 5.2rem; margin-bottom: 0.35rem;
  padding: 0.82rem 0.85rem 0.76rem;
  overflow: hidden; border: 1px solid {BORDER}; border-top: 2px solid var(--aero-accent, {CYAN});
  border-radius: 0.62rem; background: {ELEVATED_BG};
}}
.aero-kpi-icon {{ float: right; color: var(--aero-accent, {CYAN}); font-size: 0.95rem; }}
.aero-kpi-label {{
  color: {SECONDARY_TEXT}; font-size: 0.63rem; font-weight: 700;
  letter-spacing: 0.08em; line-height: 1.35; text-transform: uppercase;
}}
.aero-kpi-value {{
  margin-top: 0.32rem; color: {PRIMARY_TEXT}; font-size: 1.42rem;
  font-weight: 750; line-height: 1.12; overflow-wrap: anywhere;
}}
.aero-kpi-helper {{
  margin-top: 0.28rem; color: {SECONDARY_TEXT}; font-size: 0.68rem; line-height: 1.4;
}}
.aero-freshness {{
  display: inline-flex; align-items: center; max-width: 100%;
  margin: 0.05rem 0 0.25rem; padding: 0.22rem 0.58rem;
  border: 1px solid {BORDER}; border-radius: 999px;
  background: {ELEVATED_BG}; color: {SECONDARY_TEXT};
  font-size: 0.67rem; line-height: 1.35; overflow-wrap: anywhere;
}}
.aero-insight-card {{
  min-height: 6.1rem; margin-bottom: 0.35rem; padding: 0.78rem 0.82rem;
  border: 1px solid {BORDER}; border-left: 2px solid var(--aero-accent, {CYAN});
  border-radius: 0.58rem; background: {ELEVATED_BG};
}}
.aero-insight-label {{
  color: {SECONDARY_TEXT}; font-size: 0.62rem; font-weight: 750;
  letter-spacing: 0.08em; line-height: 1.35; text-transform: uppercase;
}}
.aero-insight-value {{
  margin-top: 0.34rem; color: {PRIMARY_TEXT}; font-size: 1.12rem;
  font-weight: 750; line-height: 1.2; overflow-wrap: anywhere;
}}
.aero-insight-detail {{
  margin-top: 0.3rem; color: {SECONDARY_TEXT}; font-size: 0.69rem;
  line-height: 1.4; overflow-wrap: anywhere;
}}
.aero-metadata-item {{
  min-height: 4.1rem; padding: 0.66rem 0.72rem;
  border: 1px solid {BORDER}; border-radius: 0.5rem;
  background: {ELEVATED_BG};
}}
.aero-metadata-label {{
  color: {SECONDARY_TEXT}; font-size: 0.61rem; font-weight: 720;
  letter-spacing: 0.07em; line-height: 1.35; text-transform: uppercase;
}}
.aero-metadata-value {{
  margin-top: 0.32rem; color: {PRIMARY_TEXT}; font-size: 0.84rem;
  font-weight: 680; line-height: 1.25; overflow-wrap: anywhere;
}}
.aero-metadata-detail {{
  margin-top: 0.18rem; color: {SECONDARY_TEXT}; font-size: 0.65rem;
  line-height: 1.4; overflow-wrap: anywhere;
}}
.aero-sensor-group {{
  min-width: 0; padding: 0.78rem 0.82rem; margin-bottom: 0.55rem;
  border: 1px solid {BORDER}; border-left: 2px solid var(--aero-accent, {CYAN});
  border-radius: 0.58rem; background: {ELEVATED_BG};
}}
.aero-sensor-group-header {{
  display: flex; align-items: center; justify-content: space-between;
  gap: 0.6rem; margin-bottom: 0.58rem; color: {PRIMARY_TEXT};
  font-size: 0.72rem; font-weight: 720; line-height: 1.35;
}}
.aero-sensor-count {{
  min-width: 1.45rem; padding: 0.1rem 0.38rem; border-radius: 999px;
  background: rgba(145, 162, 184, 0.12); color: {SECONDARY_TEXT};
  font-size: 0.65rem; text-align: center;
}}
.aero-sensor-chip-list {{
  display: flex; flex-wrap: wrap; gap: 0.32rem;
}}
.aero-sensor-chip {{
  max-width: 100%; padding: 0.2rem 0.45rem;
  border: 1px solid rgba(145, 162, 184, 0.2); border-radius: 999px;
  background: {SECONDARY_SURFACE}; color: {PRIMARY_TEXT};
  font-family: Consolas, monospace; font-size: 0.65rem;
  line-height: 1.3; overflow-wrap: anywhere;
}}
.aero-sensor-empty {{
  color: {SECONDARY_TEXT}; font-size: 0.69rem; font-style: italic;
}}
.aero-quality-check {{
  display: flex; align-items: flex-start; gap: 0.55rem;
  min-height: 3.2rem; padding: 0.68rem 0.72rem;
  border: 1px solid {BORDER}; border-radius: 0.52rem;
  background: {ELEVATED_BG}; color: {PRIMARY_TEXT};
  font-size: 0.7rem; line-height: 1.45;
}}
.aero-quality-mark {{
  flex: 0 0 1.1rem; display: grid; place-items: center;
  width: 1.1rem; height: 1.1rem; border-radius: 50%;
  background: rgba(50, 197, 155, 0.14); color: {SUCCESS};
  font-size: 0.7rem; font-weight: 800;
}}
.aero-finding-card {{
  min-height: 3.2rem; padding: 0.7rem 0.78rem;
  border: 1px solid {BORDER}; border-radius: 0.52rem;
  background: {ELEVATED_BG}; color: {PRIMARY_TEXT};
  font-size: 0.7rem; line-height: 1.45; overflow-wrap: anywhere;
}}
.aero-section-header {{
  margin: 0.75rem 0 0.42rem; color: {PRIMARY_TEXT};
  font-size: 0.91rem; font-weight: 720; letter-spacing: 0.005em; line-height: 1.35;
}}
.aero-panel-title {{
  margin: 0 0 0.2rem; color: {PRIMARY_TEXT};
  font-size: 0.82rem; font-weight: 720; line-height: 1.35;
}}
.aero-chart-description {{
  margin-bottom: 0.25rem; color: {SECONDARY_TEXT};
  font-size: 0.69rem; line-height: 1.45;
}}
.aero-status-badge {{
  display: inline-block; padding: 0.25rem 0.62rem; border: 1px solid {BORDER};
  border-radius: 999px; background: {ELEVATED_BG}; color: {PRIMARY_TEXT};
  font-size: 0.68rem; font-weight: 650;
}}
.aero-status-badge.ok {{ border-color: rgba(50, 197, 155, 0.4); }}
.aero-status-badge.warn {{ border-color: rgba(231, 174, 98, 0.48); }}
.aero-status-badge.bad {{ border-color: rgba(251, 113, 133, 0.44); }}
.aero-provenance-footer {{
  margin-top: 1.2rem; padding-top: 0.72rem; border-top: 1px solid {BORDER};
  color: {SECONDARY_TEXT}; font-size: 0.68rem; line-height: 1.55;
}}
.aero-empty {{
  padding: 1rem; border: 1px dashed {BORDER}; border-radius: 0.65rem;
  color: {SECONDARY_TEXT}; text-align: center;
}}
.aero-disclaimer {{
  margin-top: 0.7rem; padding: 0.62rem 0.75rem; border: 1px solid {BORDER};
  border-radius: 0.55rem; background: {ELEVATED_BG};
  color: {SECONDARY_TEXT}; font-size: 0.7rem; line-height: 1.5;
}}
.aero-accent-line {{
  height: 1px; margin: 0.25rem 0 0.85rem; background: {BORDER};
}}
.aero-hero {{
  margin-bottom: 0.75rem; padding: 0.9rem 1rem;
  border: 1px solid {BORDER}; border-radius: 0.62rem; background: {ELEVATED_BG};
}}
.aero-hero-title {{ color: {PRIMARY_TEXT}; font-size: 1.25rem; font-weight: 750; }}
.aero-hero-sub {{ margin-top: 0.22rem; color: {SECONDARY_TEXT}; font-size: 0.84rem; }}

[data-testid="stSidebar"] {{
  min-width: 17rem !important; max-width: 17rem !important;
  background: {SIDEBAR_BG};
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
  min-height: 2.45rem; height: auto; margin: 0.08rem 0;
  padding: 0.46rem 0.58rem; border-radius: 0.45rem;
  white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; align-items: flex-start;
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p {{
  white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; line-height: 1.32;
}}
[data-testid="stSidebar"] a[aria-current="page"] {{
  border-left: 2px solid {CYAN}; background: rgba(32, 197, 216, 0.1);
}}
[data-testid="stSidebar"] button[kind="header"] {{ display: none; }}
[data-baseweb="select"] > div {{
  border-color: {BORDER}; background: {ELEVATED_BG}; border-radius: 0.45rem;
}}
[data-baseweb="tag"] {{ background: rgba(32, 197, 216, 0.16); color: {PRIMARY_TEXT}; }}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {{
  border-color: {BORDER}; background: {ELEVATED_BG}; border-radius: 0.45rem;
}}
[data-testid="stMainBlockContainer"] {{
  max-width: 1680px; padding-top: 1rem; padding-bottom: 2.3rem;
}}
[data-testid="stDataFrame"] {{
  border: 1px solid {BORDER}; border-radius: 0.5rem; overflow: hidden;
}}
[data-testid="stMain"] {{
  overflow-x: hidden;
}}
[data-testid="stHorizontalBlock"] {{
  flex-wrap: wrap;
}}
[data-testid="stDataFrame"] [data-testid="stElementContainer"],
[data-testid="stTable"] {{
  overflow-x: auto;
}}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  gap: 0.35rem; border-bottom: 1px solid {BORDER};
  overflow-x: auto; overflow-y: hidden;
  scrollbar-width: thin;
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
  min-height: 2.35rem; padding: 0.45rem 0.72rem; color: {SECONDARY_TEXT};
  flex: 0 0 auto;
}}
[data-testid="stTabs"] [aria-selected="true"] {{
  color: {PRIMARY_TEXT}; border-bottom-color: {CYAN};
}}
[data-testid="stExpander"] {{
  border-color: {BORDER}; border-radius: 0.5rem;
}}
[data-testid="stDownloadButton"] button,
[data-testid="stButton"] button {{
  min-height: 2.25rem; border-color: {BORDER}; border-radius: 0.45rem;
}}
[data-testid="stAlert"] {{ border-radius: 0.5rem; }}
[data-testid="stVerticalBlock"] {{ gap: 0.82rem; }}
[data-testid="stHorizontalBlock"] {{ gap: 0.82rem; }}
h1 {{
  color: {PRIMARY_TEXT}; font-size: clamp(1.7rem, 2.15vw, 2.25rem);
  letter-spacing: -0.035em; line-height: 1.15;
}}
h2, h3 {{ color: {PRIMARY_TEXT}; }}
p, li {{ line-height: 1.5; }}

@media (max-width: 1050px) {{
  [data-testid="stSidebar"] {{ min-width: 15.75rem !important; max-width: 15.75rem !important; }}
  [data-testid="stHorizontalBlock"] [data-testid="stColumn"] {{
    flex: 1 1 calc(50% - 0.82rem) !important;
    min-width: min(18rem, 100%) !important;
  }}
  .aero-page-header {{ flex-direction: column; }}
  .aero-page-header-sources {{ justify-content: flex-start; }}
}}
@media (max-width: 650px) {{
  .aero-topbar {{ align-items: flex-start; flex-direction: column; }}
  .aero-topbar-meta {{ justify-content: flex-start; }}
  [data-testid="stSidebar"] {{ min-width: 15rem !important; max-width: 15rem !important; }}
  [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
    min-height: 2.75rem; padding: 0.58rem;
  }}
  [data-testid="stMainBlockContainer"] {{ padding-left: 0.75rem; padding-right: 0.75rem; }}
  [data-testid="stHorizontalBlock"] [data-testid="stColumn"] {{
    flex: 1 1 100% !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 100% !important;
  }}
  [data-testid="stDownloadButton"] button,
  [data-testid="stButton"] button,
  [data-baseweb="select"] {{ min-height: 2.75rem; }}
  [data-testid="stTabs"] [data-baseweb="tab"] {{
    min-height: 2.75rem; padding: 0.55rem 0.68rem;
  }}
  .aero-kpi-value {{ font-size: 1.22rem; }}
  .aero-kpi-card {{ min-height: 4.8rem; }}
  .aero-page-header-sources {{ width: 100%; }}
  .aero-source-badge {{ max-width: 100%; white-space: normal; }}
}}
</style>
"""


def apply_theme() -> None:
    """Apply the shared project-owned component styles."""
    st.markdown(_CSS, unsafe_allow_html=True)


def accent_line() -> None:
    """Render a restrained divider below the page header."""
    st.markdown('<div class="aero-accent-line"></div>', unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render the AEROCORE brand block in the sidebar."""
    with st.sidebar:
        st.markdown(
            '<div class="aero-brand">'
            '<div class="aero-brand-mark">A</div>'
            '<div><div class="aero-brand-title">AEROCORE OS</div>'
            '<div class="aero-brand-sub">MRO Intelligence</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )
