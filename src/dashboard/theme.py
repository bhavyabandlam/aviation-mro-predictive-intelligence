"""AEROCORE OS design tokens and scoped Streamlit presentation styles."""

from __future__ import annotations

import streamlit as st

MAIN_BG = "#060B14"
SIDEBAR_BG = "#0C1422"
SUNKEN_BG = "#080E19"
ELEVATED_BG = "#0C1422"
SECONDARY_SURFACE = "#111E30"
OVERLAY_BG = "#18263B"
CYAN = "#20C5D8"
BLUE = "#4D9BFF"
VIOLET = "#9578E8"
WARNING = "#F5B041"
SUCCESS = BLUE
CRITICAL = "#F26D5B"
PRIMARY_TEXT = "#F1F5FA"
SECONDARY_TEXT = "#91A2B8"
BORDER = "#26384D"
HAIRLINE = "rgba(148, 163, 184, 0.14)"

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
  --aero-surface-sunken: {SUNKEN_BG};
  --aero-surface-raised: {ELEVATED_BG};
  --aero-surface-overlay: {OVERLAY_BG};
  --aero-surface: {ELEVATED_BG};
  --aero-surface-secondary: {SECONDARY_SURFACE};
  --aero-cyan: {CYAN};
  --aero-blue: {BLUE};
  --aero-violet: {VIOLET};
  --aero-amber: {WARNING};
  --aero-green: {SUCCESS};
  --aero-critical: {CRITICAL};
  --aero-text: {PRIMARY_TEXT};
  --aero-muted: {SECONDARY_TEXT};
  --aero-border: {BORDER};
  --aero-hairline: {HAIRLINE};
  --aero-radius-sm: 0.4rem;
  --aero-radius-md: 0.6rem;
  --aero-space-1: 0.25rem;
  --aero-space-2: 0.5rem;
  --aero-space-3: 0.75rem;
  --aero-space-4: 1rem;
  font-variant-numeric: tabular-nums;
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
  gap: 0.8rem; min-height: 2.35rem; margin: 0 0 0.85rem;
  padding: 0.35rem 0.72rem; border: 1px solid {HAIRLINE}; border-radius: 0.55rem;
  background: {SUNKEN_BG}; color: {SECONDARY_TEXT}; font-size: 0.67rem;
}}
.aero-topbar-brand {{
  color: {PRIMARY_TEXT}; font-size: 0.68rem; font-weight: 800;
  letter-spacing: 0.12em; white-space: nowrap;
}}
.aero-topbar-meta {{
  display: flex; align-items: center; justify-content: flex-end;
  gap: 0.38rem 0.9rem; flex-wrap: wrap; min-width: 0;
}}
.aero-topbar-item {{ white-space: nowrap; font-variant-numeric: tabular-nums; }}
.aero-status-dot {{
  display: inline-block; width: 0.42rem; height: 0.42rem; margin-right: 0.38rem;
  border-radius: 50%; background: {SUCCESS}; vertical-align: 0.03rem;
}}

.aero-page-eyebrow {{
  margin: 0 0 0.32rem; color: {CYAN}; font-size: 0.62rem;
  font-weight: 750; letter-spacing: 0.13em; text-transform: uppercase;
}}
.aero-page-header {{
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 1rem; margin-bottom: 0.85rem; min-width: 0;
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
  border-radius: 999px; background: {SUNKEN_BG};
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
  position: relative; display: flex; flex-direction: column; height: 100%;
  min-height: 6rem; margin-bottom: 0.25rem; padding: 0.75rem 0.8rem 0.7rem;
  overflow: hidden; border: 1px solid {HAIRLINE};
  border-top: 1px solid rgba(255,255,255,0.12);
  border-left: 2px solid var(--aero-accent, {CYAN});
  border-radius: 0.6rem; background: {ELEVATED_BG};
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}}
.aero-kpi-icon {{ float: right; color: var(--aero-accent, {CYAN}); font-size: 0.95rem; }}
.aero-kpi-label {{
  color: {SECONDARY_TEXT}; font-size: 0.63rem; font-weight: 700;
  letter-spacing: 0.08em; line-height: 1.35; text-transform: uppercase;
}}
.aero-kpi-value {{
  margin-top: 0.3rem; color: {PRIMARY_TEXT};
  font-size: clamp(1.4rem, 2.2vw, 2.15rem);
  font-weight: 680; line-height: 1.08; letter-spacing: -0.025em;
  font-variant-numeric: tabular-nums; overflow-wrap: anywhere;
}}
.aero-kpi-helper {{
  margin-top: auto; padding-top: 0.4rem; color: {SECONDARY_TEXT};
  font-size: 0.68rem; line-height: 1.4; overflow-wrap: anywhere;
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
  border: 1px solid {HAIRLINE}; border-left: 2px solid var(--aero-accent, {CYAN});
  border-radius: 0.58rem; background: {ELEVATED_BG};
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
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
  border: 1px solid {HAIRLINE}; border-radius: 0.5rem;
  background: {ELEVATED_BG}; box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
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
  background: {SUNKEN_BG}; color: {PRIMARY_TEXT};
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
  margin: 0.65rem 0 0.35rem; color: {PRIMARY_TEXT};
  font-size: 0.88rem; font-weight: 680; letter-spacing: 0.005em; line-height: 1.35;
}}
.aero-panel-title {{
  margin: 0 0 0.28rem; color: {PRIMARY_TEXT};
  font-size: 0.76rem; font-weight: 700; letter-spacing: 0.065em;
  line-height: 1.4; text-transform: uppercase;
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
.aero-status-badge.ok {{ border-color: rgba(77, 155, 255, 0.4); }}
.aero-status-badge.warn {{ border-color: rgba(245, 176, 65, 0.48); }}
.aero-status-badge.bad {{ border-color: rgba(242, 109, 91, 0.44); }}
.aero-provenance-footer {{
  margin-top: 1.2rem; padding-top: 0.72rem; border-top: 1px solid {BORDER};
  color: {SECONDARY_TEXT}; font-size: 0.68rem; line-height: 1.55;
}}
.aero-empty {{
  display: flex; align-items: center; justify-content: center; gap: 0.55rem;
  min-height: 4rem; padding: 0.85rem 1rem; border: 1px dashed {HAIRLINE};
  border-radius: 0.6rem; background: rgba(10,21,37,0.55);
  color: {SECONDARY_TEXT}; text-align: left; line-height: 1.45;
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

.aero-triage-card, .aero-driver-card, .aero-cockpit-card {{
  box-sizing: border-box; height: 100%; min-width: 0; padding: 0.72rem;
  border: 1px solid {HAIRLINE}; border-radius: 0.58rem;
  background: {ELEVATED_BG}; box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}}
.aero-triage-card {{
  display: flex; flex-direction: column; justify-content: space-between;
  height: 158px; min-height: 158px; border-top: 2px solid var(--aero-accent, {BLUE});
  padding: 0.55rem 0.62rem; gap: 0.18rem; overflow: hidden;
}}
.aero-triage-label, .aero-zone-eyebrow {{
  color: {SECONDARY_TEXT}; font-size: 0.67rem; font-weight: 750;
  letter-spacing: 0.08em; line-height: 1.35; text-transform: uppercase;
}}
.aero-triage-status {{
  margin-top: 0.12rem; color: var(--aero-accent, {BLUE});
  font-size: 0.76rem; font-weight: 700;
}}
.aero-triage-value {{
  margin: 0.12rem 0 0.12rem; color: {PRIMARY_TEXT};
  font-size: clamp(1.4rem, 2.2vw, 2.15rem); font-weight: 680;
  line-height: 1.08; letter-spacing: -0.02em; overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
}}
.ac-rul-hero-main {{
  display: grid; grid-template-columns: 3.8rem minmax(0, 1fr);
  align-items: center; gap: 0 0.35rem; min-width: 0;
}}
.ac-life-gauge {{
  grid-row: span 3; width: 3.8rem; height: 2.45rem; overflow: visible;
}}
.ac-life-gauge path {{
  fill: none; stroke-width: 7; stroke-linecap: round;
}}
.ac-life-gauge .track {{ stroke: rgba(148,163,184,0.2); }}
.ac-life-gauge .progress {{
  stroke: {BLUE}; transform: rotate(0deg); transform-origin: center;
}}
.aero-triage-metrics {{
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.28rem 0.55rem; padding-top: 0.28rem;
  border-top: 1px solid {HAIRLINE};
}}
.aero-triage-metric {{
  display: flex; flex-direction: column; gap: 0.08rem; min-width: 0;
}}
.aero-triage-metric span {{
  color: {SECONDARY_TEXT}; font-size: 0.58rem; line-height: 1.2;
}}
.aero-triage-metric b {{
  color: {PRIMARY_TEXT}; font-size: 0.62rem; line-height: 1.2;
  font-variant-numeric: tabular-nums; white-space: nowrap;
}}
.ac-rul-hero-value {{
  min-width: 0; color: {PRIMARY_TEXT}; font-size: clamp(1.05rem, 1.55vw, 1.35rem);
  font-weight: 760; line-height: 1.05; letter-spacing: -0.02em;
  overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
}}
.ac-rul-status {{
  justify-self: start; max-width: 100%; padding: 0.11rem 0.35rem;
  border: 1px solid {HAIRLINE}; border-radius: 999px; color: {SECONDARY_TEXT};
  font-size: 0.57rem; line-height: 1.2; white-space: nowrap;
}}
.ac-rul-delta {{
  color: {SECONDARY_TEXT}; font-size: 0.59rem; line-height: 1.2;
  font-variant-numeric: tabular-nums; white-space: nowrap;
}}
.ac-rul-hero-no-gauge {{ grid-template-columns: minmax(0, 1fr); }}
.aero-triage-progress {{
  height: 0.22rem; margin: 0; overflow: hidden;
  border-radius: 999px; background: rgba(148,163,184,0.13);
}}
.aero-triage-progress span {{
  display: block; height: 100%; border-radius: inherit;
  background: var(--aero-accent, {BLUE});
}}
.aero-triage-progress-meta {{
  display: flex; justify-content: space-between; gap: 0.4rem;
  color: {SECONDARY_TEXT}; font-size: 0.56rem; line-height: 1.1;
}}
.aero-triage-progress-meta b {{
  color: {PRIMARY_TEXT}; font-variant-numeric: tabular-nums;
}}
.aero-triage-detail {{
  margin-top: 0; color: {SECONDARY_TEXT}; font-size: 0.58rem;
  line-height: 1.2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.aero-rul-legend {{
  display: flex; align-items: center; justify-content: center; flex-wrap: nowrap;
  gap: 0.6rem; min-width: 0; margin: 0.12rem 0 0.2rem;
  color: {SECONDARY_TEXT}; font-size: 0.62rem; line-height: 1.25;
}}
.aero-rul-legend-item {{
  display: inline-flex; align-items: center; gap: 0.26rem;
  white-space: nowrap;
}}
.aero-rul-legend-item i {{
  display: inline-block; width: 0.48rem; height: 0.48rem; border-radius: 2px;
  background: #33465E; flex: 0 0 auto;
}}
.aero-rul-legend-item i.predicted {{ background: {BLUE}; }}
.aero-rul-legend-item i.observed {{
  border: 1px solid {WARNING}; border-radius: 50%; background: transparent;
}}
.aero-triage-detail {{
  margin-top: 0.08rem; color: {SECONDARY_TEXT}; font-size: 0.64rem;
  line-height: 1.4; overflow-wrap: anywhere;
}}
.ac-driver-card {{
  box-sizing: border-box; display: flex; flex-direction: column;
  justify-content: space-between; gap: 0.28rem; width: 100%;
  height: 158px; min-height: 158px; min-width: 0; overflow: hidden;
  padding: 0.55rem 0.62rem; border: 1px solid {HAIRLINE};
  border-top: 2px solid var(--aero-accent, {BLUE}); border-radius: 0.58rem;
  background: {ELEVATED_BG}; box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}}
.ac-driver-heading {{
  display: flex; justify-content: space-between; align-items: flex-start;
  gap: 0.35rem; min-width: 0;
}}
.ac-driver-heading > div {{ display: flex; flex-direction: column; min-width: 0; }}
.ac-driver-heading strong {{
  color: {PRIMARY_TEXT}; font-size: 0.82rem; line-height: 1.2;
}}
.ac-driver-heading small {{
  color: {SECONDARY_TEXT}; font-size: 0.65rem; line-height: 1.2;
  overflow-wrap: anywhere;
}}
.ac-driver-rank {{
  flex: 0 0 auto; padding: 0.12rem 0.35rem; border: 1px solid {HAIRLINE};
  border-radius: 999px; color: {PRIMARY_TEXT}; font-size: 0.65rem;
  font-variant-numeric: tabular-nums;
}}
.ac-driver-visuals {{
  display: grid; grid-template-columns: 3.25rem minmax(0, 1fr);
  align-items: center; gap: 0.42rem; min-width: 0;
}}
.ac-shap-share {{
  position: relative; display: grid; justify-items: center; align-content: center;
  min-width: 0; color: {PRIMARY_TEXT}; line-height: 1;
}}
.ac-shap-share svg {{ width: 2.65rem; height: 2.65rem; transform: rotate(-90deg); }}
.ac-shap-share circle {{ fill: none; stroke-width: 3.5; }}
.ac-shap-share .track {{ stroke: rgba(148,163,184,0.18); }}
.ac-shap-share .value {{
  stroke: var(--aero-accent, {BLUE}); stroke-linecap: round;
}}
.ac-shap-share b {{
  position: absolute; top: 1.05rem; font-size: 0.63rem;
  font-variant-numeric: tabular-nums;
}}
.ac-shap-share small {{
  position: absolute; top: 1.65rem; color: {SECONDARY_TEXT}; font-size: 0.5rem;
}}
.ac-driver-bars {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  align-items: end; gap: 0.4rem; min-width: 0; height: 4.25rem;
}}
.ac-driver-bar {{
  display: grid; grid-template-rows: auto 1fr auto; justify-items: center;
  gap: 0.12rem; min-width: 0; height: 100%;
}}
.ac-driver-bar b {{
  max-width: 100%; color: {PRIMARY_TEXT}; font-size: 0.61rem; line-height: 1.1;
  overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
}}
.ac-driver-bar span {{
  display: flex; align-items: end; justify-content: center;
  width: 100%; min-height: 1.45rem; border-bottom: 1px solid {BORDER};
}}
.ac-driver-bar i {{
  display: block; width: 0.78rem; min-height: 2px; max-height: 100%;
  border-radius: 0.18rem 0.18rem 0 0; background: var(--aero-accent, {BLUE});
}}
.ac-driver-bar i.unavailable {{ height: 2px !important; background: {SECONDARY_TEXT}; }}
.ac-driver-bar small {{ color: {SECONDARY_TEXT}; font-size: 0.59rem; line-height: 1.1; }}
.ac-driver-footer {{
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 0.25rem; min-width: 0;
}}
.ac-driver-footer span {{
  min-width: 0; color: #9AB0CE; font-size: 0.65625rem; line-height: 1.3;
  white-space: nowrap; font-variant-numeric: tabular-nums;
}}
.ac-driver-footer b {{
  flex: 0 0 auto; color: {PRIMARY_TEXT}; font-size: 0.68rem;
  font-variant-numeric: tabular-nums;
}}
.aero-driver-head, .aero-driver-measure {{
  display: flex; justify-content: space-between; align-items: baseline;
  gap: 0.35rem; min-width: 0;
}}
.aero-driver-head {{
  color: {PRIMARY_TEXT}; font-size: 0.82rem; font-weight: 750;
}}
.aero-driver-rank, .aero-driver-units {{
  color: {SECONDARY_TEXT}; font-size: 0.68rem; white-space: normal;
  font-variant-numeric: tabular-nums;
}}
.aero-driver-feature {{
  min-height: 1.6rem; margin-top: 0.1rem; color: #C2CDD9;
  font-size: 0.78rem; line-height: 1.35; overflow-wrap: anywhere;
}}
.aero-driver-measure {{
  flex-direction: column; align-items: stretch; margin-top: 0.1rem;
  color: {SECONDARY_TEXT}; font-size: 0.7rem; line-height: 1.4;
  font-variant-numeric: tabular-nums;
}}
.aero-driver-measure span {{ display: flex; justify-content: space-between; gap: 0.4rem; }}
.aero-driver-measure b {{ color: {PRIMARY_TEXT}; font-weight: 650; }}
.aero-driver-comparison {{
  position: relative; height: 0.72rem; margin: 0.08rem 0 0;
}}
.aero-driver-comparison::before {{
  position: absolute; top: 0.32rem; left: 0; right: 0; height: 1px;
  background: rgba(148,163,184,0.2); content: "";
}}
.aero-driver-comparison-range {{
  position: absolute; top: 0.29rem; left: var(--range-start);
  width: var(--range-width); height: 3px; border-radius: 999px;
  background: color-mix(in srgb, var(--aero-accent, {BLUE}) 58%, transparent);
}}
.aero-driver-comparison-baseline, .aero-driver-comparison-selected {{
  position: absolute; top: 0.19rem; left: var(--baseline-position);
  width: 0.38rem; height: 0.38rem; border: 1px solid {PRIMARY_TEXT};
  border-radius: 50%; background: {SUNKEN_BG}; transform: translateX(-50%);
}}
.aero-driver-comparison-selected {{
  left: var(--selected-position); border-color: var(--aero-accent, {BLUE});
  background: var(--aero-accent, {BLUE});
}}
.aero-driver-footer {{
  display: grid; grid-template-columns: 1fr auto; align-items: center; gap: 0.2rem 0.35rem;
  margin-top: auto;
}}
.aero-driver-delta-label {{
  color: {SECONDARY_TEXT}; font-size: 0.67rem; line-height: 1.25;
}}
.aero-driver-delta {{
  padding: 0.12rem 0.32rem;
  border: 1px solid color-mix(in srgb, var(--aero-accent, {BLUE}) 32%, transparent);
  border-radius: 999px; background: color-mix(in srgb, var(--aero-accent, {BLUE}) 10%, transparent);
  color: {PRIMARY_TEXT}; font-size: 0.68rem; font-weight: 700;
  font-variant-numeric: tabular-nums; white-space: nowrap;
}}
.aero-driver-units {{ grid-column: 1 / -1; text-align: right; }}
.ac-row2-grid {{
  display: grid; grid-template-columns: 1.2fr repeat(3, minmax(0, 1fr));
  gap: 12px; align-items: stretch; width: 100%; min-width: 0;
}}
.ac-row2-card {{
  box-sizing: border-box; display: flex; flex-direction: column;
  gap: 0.5rem; height: 158px; min-width: 0; overflow: hidden;
  padding: 14px 16px; border: 1px solid {HAIRLINE}; border-radius: 0.65rem;
  border-top: 2px solid var(--driver-accent, {BLUE});
  background: {ELEVATED_BG}; box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}}
.ac-row2-eyebrow {{
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 0.5rem; min-width: 0; min-height: 1.25rem;
  color: {PRIMARY_TEXT}; font-size: 0.65625rem; font-weight: 700;
  letter-spacing: 0.08em; line-height: 1.25; text-transform: uppercase;
}}
.ac-driver-title {{ display: flex; flex-direction: column; min-width: 0; overflow: hidden; }}
.ac-driver-title strong {{
  overflow: hidden; color: {PRIMARY_TEXT}; font-size: 0.65625rem;
  font-weight: 700; text-overflow: ellipsis; white-space: nowrap;
}}
.ac-driver-title span {{
  overflow: hidden; color: #8FA3BF; font-size: 0.6875rem;
  font-weight: 450; letter-spacing: 0; text-overflow: ellipsis;
  text-transform: none; white-space: nowrap;
}}
.ac-shap-pill {{
  flex: 0 0 auto; padding: 0.2rem 0.45rem;
  border: 1px solid color-mix(in srgb, var(--driver-accent) 45%, transparent);
  border-radius: 999px;
  background: color-mix(in srgb, var(--driver-accent) 12%, transparent);
  color: var(--driver-accent); font-size: 0.65625rem; font-weight: 700;
  letter-spacing: 0; line-height: 1.2; white-space: nowrap;
  font-variant-numeric: tabular-nums; text-transform: none;
}}
.ac-rul-content {{
  display: grid; grid-template-columns: 7.5rem minmax(0, 1fr);
  align-items: center; gap: 0.65rem; min-width: 0; flex: 1 1 auto;
}}
.ac-rul-gauge {{ display: block; width: 7.5rem; max-width: 100%; height: auto; }}
.ac-rul-gauge path {{ fill: none; stroke-width: 9; stroke-linecap: round; }}
.ac-rul-track {{ stroke: rgba(148,163,184,0.22); }}
.ac-rul-arc {{ stroke: {BLUE}; }}
.ac-rul-gauge text {{
  fill: {PRIMARY_TEXT}; font-family: Segoe UI, sans-serif;
  font-size: 13px; font-weight: 700; font-variant-numeric: tabular-nums;
}}
.ac-rul-primary {{
  display: flex; flex-direction: column; align-items: flex-start;
  gap: 0.2rem; min-width: 0;
}}
.ac-rul-primary > b {{
  color: {PRIMARY_TEXT}; font-size: clamp(1rem, 1.35vw, 1.35rem);
  font-weight: 760; line-height: 1.05; overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
}}
.ac-status-pill {{
  max-width: 100%; padding: 0.14rem 0.4rem; overflow: hidden;
  border: 1px solid {HAIRLINE}; border-radius: 999px;
  color: #8FA3BF; font-size: 0.625rem; line-height: 1.2;
  text-overflow: ellipsis; white-space: nowrap;
}}
.ac-rul-primary small {{ color: #8FA3BF; font-size: 0.65625rem; line-height: 1.2; }}
.ac-rul-footer {{
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.45rem; min-width: 0; padding-top: 0.42rem;
  border-top: 1px solid {HAIRLINE};
}}
.ac-rul-footer > div {{ display: flex; flex-direction: column; min-width: 0; gap: 0.1rem; }}
.ac-rul-footer span {{ color: #8FA3BF; font-size: 0.625rem; line-height: 1.15; }}
.ac-rul-footer b {{
  overflow: hidden; color: {PRIMARY_TEXT}; font-size: 0.65625rem;
  line-height: 1.2; text-overflow: ellipsis; white-space: nowrap;
  font-variant-numeric: tabular-nums;
}}
.ac-bullet-row {{ display: flex; flex-direction: column; gap: 0.3rem; min-width: 0; }}
.ac-bullet-label {{
  display: flex; justify-content: space-between; gap: 0.5rem; min-width: 0;
  color: #8FA3BF; font-size: 0.6875rem; line-height: 1.2;
}}
.ac-bullet-label b {{
  color: {PRIMARY_TEXT}; font-size: 0.6875rem; font-weight: 650;
  font-variant-numeric: tabular-nums;
}}
.ac-bullet-track {{
  position: relative; width: 100%; height: 8px; overflow: visible;
  border-radius: 999px; background: rgba(148,163,184,0.14);
}}
.ac-bullet-fill {{
  position: absolute; inset: 0 auto 0 0; display: block;
  height: 8px; border-radius: inherit;
}}
.ac-bullet-fill.baseline {{ background: #53657C; }}
.ac-bullet-fill.selected {{ background: var(--driver-accent); }}
.ac-bullet-marker {{
  position: absolute; z-index: 1; top: -2px; bottom: -2px; width: 2px;
  background: #E3EAF2; box-shadow: 0 0 0 1px rgba(6,11,20,0.65);
}}
.ac-driver-card .ac-driver-footer {{
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 0.5rem; min-width: 0; margin-top: auto; padding-top: 0.35rem;
  border-top: 1px solid {HAIRLINE};
}}
.ac-driver-card .ac-driver-footer span {{
  min-width: 0; overflow: hidden; color: #8FA3BF; font-size: 0.65625rem;
  line-height: 1.3; text-overflow: ellipsis; white-space: nowrap;
  font-variant-numeric: tabular-nums;
}}
.ac-driver-card .ac-driver-footer b {{
  flex: 0 0 auto; color: {PRIMARY_TEXT}; font-size: 0.75rem;
  font-weight: 700; font-variant-numeric: tabular-nums;
}}
.ac-driver-empty > span {{ color: #8FA3BF; font-size: 0.75rem; }}
.ac-row3-title {{
  color: {PRIMARY_TEXT}; font-size: 0.8125rem; font-weight: 650;
  letter-spacing: 0.055em; line-height: 1.25; text-transform: uppercase;
}}
.ac-horizon-title {{ display: block; margin-bottom: 4px; }}
.ac-inline-legend.ac-horizon-legend {{
  display: flex; flex-wrap: wrap; gap: 6px 10px; margin-bottom: 6px;
  font-size: 10.5px;
}}
.ac-row3-heading {{
  display: flex; align-items: center; justify-content: space-between;
  gap: 0.5rem; min-width: 0;
}}
.ac-sensor-title {{
  flex: 0 0 auto; color: {PRIMARY_TEXT}; font-size: 0.65625rem;
  letter-spacing: 0.055em; white-space: nowrap;
}}
.ac-inline-legend, .ac-channel-legend {{
  display: flex; align-items: center; justify-content: flex-end;
  flex-wrap: wrap; gap: 0.35rem 0.55rem; min-width: 0;
  color: #8FA3BF; font-size: 0.65625rem; line-height: 1.2;
}}
.ac-inline-legend span, .ac-channel-legend span {{
  display: inline-flex; align-items: center; gap: 0.25rem; white-space: nowrap;
}}
.ac-inline-legend i, .ac-channel-legend i {{
  display: inline-block; width: 0.48rem; height: 0.48rem;
  flex: 0 0 auto; border-radius: 50%; background: #53657C;
}}
.ac-inline-legend i.selected {{ background: {BLUE}; }}
.ac-inline-legend i.baseline {{ background: #91A2B8; }}
.ac-inline-legend i.flagged {{ background: {CRITICAL}; }}
.ac-inline-legend i.elapsed {{ background: #53657C; }}
.ac-inline-legend i.predicted {{ background: {BLUE}; }}
.ac-inline-legend i.observed {{ background: {WARNING}; }}
.ac-legend-separator {{ color: rgba(148,163,184,0.45); }}
.ac-channel-legend {{
  justify-content: flex-start; min-height: 1.25rem; margin-top: 6px;
}}
.ac-channel-legend i {{ background: var(--driver-accent, {CYAN}); }}
.ac-row3-footer {{
  margin-top: auto; padding-top: 0.35rem; border-top: 1px solid {HAIRLINE};
  color: #8FA3BF; font-size: 0.65625rem; line-height: 1.25;
}}
.ac-horizon-summary {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.45rem; min-width: 0; padding: 0.6rem;
  border: 1px solid {HAIRLINE}; border-radius: 0.5rem;
  background: {SUNKEN_BG};
}}
.ac-horizon-summary > div {{ display: flex; flex-direction: column; gap: 0.1rem; min-width: 0; }}
.ac-horizon-summary span {{ color: #8FA3BF; font-size: 0.65625rem; line-height: 1.2; }}
.ac-horizon-summary b {{
  overflow: hidden; color: {PRIMARY_TEXT}; font-size: 0.75rem;
  text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums;
}}
.st-key-ac-row3-grid [data-testid="stHorizontalBlock"] {{
  flex-wrap: nowrap; align-items: stretch; gap: 12px;
}}
.st-key-ac-row3-left, .st-key-ac-row3-center, .st-key-ac-row3-right {{
  box-sizing: border-box; display: flex; flex-direction: column;
  height: 100%; min-height: 390px; min-width: 0;
}}
.st-key-ac-row3-left [data-testid="stVerticalBlock"],
.st-key-ac-row3-center [data-testid="stVerticalBlock"],
.st-key-ac-row3-right [data-testid="stVerticalBlock"] {{
  height: 100%; min-width: 0; gap: 0.45rem;
}}
.st-key-ac-row3-sensor-chart {{ min-width: 0; margin-top: 8px; }}
.st-key-ac-row3-cutaway .ac-cutaway-well {{
  height: auto; min-height: 0; flex: 1 1 auto; padding: 0;
  border: 0; background: transparent;
}}
.st-key-ac-row3-cutaway .ac-cutaway-image,
.st-key-ac-row3-cutaway .ac-cutaway-svg {{
  width: 100%; height: auto; max-height: 215px; align-self: center; border: 0;
}}
.st-key-ac-row3-cutaway .ac-cutaway-caption {{ display: none; }}
.aero-cockpit-card {{
  display: flex; flex-direction: column; gap: 0.5rem;
  background: {SUNKEN_BG};
}}
.ac-cutaway-well {{
  box-sizing: border-box; display: flex; flex-direction: column;
  align-items: stretch; justify-content: center; gap: 0.35rem;
  width: 100%; height: 310px; min-width: 0; padding: 0.45rem;
  border: 1px solid {HAIRLINE}; border-radius: 0.58rem;
  background: radial-gradient(ellipse at 50% 45%, rgba(77,155,255,0.07),
    transparent 68%), {SUNKEN_BG};
}}
.ac-cutaway-image, .ac-cutaway-svg {{
  display: block; width: 100%; height: 270px; min-width: 0;
  object-fit: contain; border-radius: 0.45rem;
}}
.ac-cutaway-caption {{
  color: {SECONDARY_TEXT}; text-align: center; font-size: 0.6875rem;
  line-height: 1.2;
}}
.st-key-aero-driver-grid-top, .st-key-aero-driver-grid-more {{
  min-width: 0;
}}
.st-key-aero-driver-grid-top [data-testid="stColumn"],
.st-key-aero-driver-grid-more [data-testid="stColumn"] {{
  min-width: 0 !important;
}}
.st-key-aero_executive_view [data-testid="stSegmentedControl"] button {{
  min-height: 2.75rem;
}}
.aero-cutaway text {{
  fill: {SECONDARY_TEXT}; font-family: system-ui, sans-serif;
  font-size: 32px; font-weight: 650; letter-spacing: 0.02em;
}}
.aero-cutaway-pin path {{
  fill: none; stroke: {CYAN}; stroke-opacity: 0.68; stroke-width: 1;
}}
.aero-cutaway-pin circle {{
  fill: {CYAN}; stroke: {MAIN_BG}; stroke-width: 2;
}}
.aero-cutaway-pin path {{ stroke: currentColor; stroke-opacity: 0.88; stroke-width: 1.5; }}
.aero-cutaway-pin circle {{
  fill: currentColor; filter: drop-shadow(0 0 3px currentColor);
}}
.aero-cockpit-caption {{
  margin-top: auto; color: {SECONDARY_TEXT}; font-size: 0.65rem; line-height: 1.4;
}}
.st-key-aero-command-header [data-testid="stHorizontalBlock"] {{
  align-items: center;
}}
.st-key-aero-command-header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
  align-self: center; min-width: 0 !important;
}}
.st-key-aero-command-header .aero-regime-badge {{
  min-height: 2.75rem; align-self: center;
}}
.st-key-aero-command-header [data-baseweb="select"] > div {{
  min-height: 2.75rem; align-items: center;
}}
.st-key-aero-command-header [data-testid="stSelectbox"] {{
  align-self: center; display: flex; align-items: center; min-height: 2.75rem;
}}
.st-key-aero-command-header
[data-testid="stHorizontalBlock"] [data-testid="stColumn"]
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2)
[data-testid="stMarkdown"] {{
  display: flex; align-items: center; min-height: 2.75rem;
}}
.st-key-aero-command-header
[data-testid="stHorizontalBlock"] [data-testid="stColumn"]
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2)
[data-testid="stMarkdown"] > div {{
  min-height: 2.75rem;
}}
.st-key-aero-command-header .aero-regime-badge {{
  position: relative; top: -0.5rem;
}}
.aero-cockpit-title {{
  color: {PRIMARY_TEXT}; font-size: 0.72rem; font-weight: 750;
  letter-spacing: 0.055em; line-height: 1.35; text-transform: uppercase;
}}
.st-key-aero-cockpit-grid {{ align-items: stretch; min-width: 0; }}
.aero-sensor-chart-stack [data-testid="stPlotlyChart"] {{
  min-width: 0; padding: 0; background: {SUNKEN_BG};
}}
.aero-table-wrap {{ width: 100%; max-width: 100%; overflow-x: auto; }}
.aero-metadata-value, .aero-driver-feature, .aero-triage-detail {{
  overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
}}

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
  border-left: 2px solid {CYAN}; background: rgba(32, 197, 216, 0.065);
}}
[data-testid="stSidebar"] button[kind="header"] {{ display: none; }}
[data-baseweb="select"] > div {{
  border: 1px solid {HAIRLINE}; background: {SUNKEN_BG}; border-radius: 0.45rem;
  transition: border-color 150ms ease, box-shadow 150ms ease;
}}
[data-baseweb="select"] > div:hover {{ border-color: rgba(148,163,184,0.3); }}
[data-baseweb="popover"] {{ background: {OVERLAY_BG}; border: 1px solid {HAIRLINE}; }}
[data-baseweb="tag"] {{ background: rgba(32, 197, 216, 0.16); color: {PRIMARY_TEXT}; }}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {{
  border: 1px solid {HAIRLINE}; background: {SUNKEN_BG}; border-radius: 0.45rem;
}}
[data-testid="stMainBlockContainer"] {{
  width: 100%; max-width: 1520px; margin-inline: auto;
  padding-top: 1rem; padding-bottom: 2rem;
}}
.aero-page-eyebrow {{ line-height: 1.4; }}
.aero-regime-badge {{ font-variant-numeric: tabular-nums; }}
.st-key-aero-command-header {{
  width: 100%; min-width: 0; margin-bottom: 0.35rem;
}}
.st-key-aero-command-header
> [data-testid="stLayoutWrapper"]
> [data-testid="stHorizontalBlock"] {{
  align-items: center; gap: 0.65rem;
}}
.st-key-aero-command-header [data-testid="stColumn"] {{
  min-width: 0 !important;
}}
.st-key-aero-command-header h1 {{
  margin: 0; padding: 0; font-size: clamp(1.45rem, 2vw, 2rem);
  letter-spacing: -0.035em; line-height: 1.1;
}}
.st-key-aero-command-header [data-testid="stCaptionContainer"] {{
  margin-top: 0.2rem; line-height: 1.35;
}}
.st-key-aero-command-header [data-testid="stButtonGroup"] {{
  display: flex; align-items: center; min-height: 2.75rem;
}}
.aero-regime-badge {{
  min-height: 2.75rem; align-self: stretch; justify-content: center;
  padding-inline: 0.5rem; border-radius: 0.48rem; white-space: normal;
}}
.aero-regime-badge.fd001 {{ border-color: rgba(77,155,255,0.34); color: #A9C9F0; }}
.aero-regime-badge.fd002 {{ border-color: rgba(32,197,216,0.32); color: #A5DDE1; }}
.aero-regime-badge.fd003 {{ border-color: rgba(149,120,232,0.36); color: #C9B9F1; }}
[data-testid="stDataFrame"] {{
  max-width: 100%; min-width: 0; border: 1px solid {HAIRLINE};
  border-radius: 0.5rem; overflow-x: auto; overflow-y: hidden;
}}
[data-testid="stHorizontalBlock"] {{
  flex-wrap: wrap; align-items: stretch; min-width: 0;
  gap: var(--aero-space-2);
}}
[data-testid="stColumn"], [data-testid="column"] {{ min-width: 0 !important; }}
[data-testid="stDataFrame"] [data-testid="stElementContainer"],
[data-testid="stTable"] {{
  overflow-x: auto;
  max-width: 100%; min-width: 0;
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
[data-testid="stTabs"] [data-baseweb="tab-border"] {{ background: transparent; }}
[data-testid="stRadio"] label {{ min-height: 2.75rem; align-items: center; }}
[data-testid="stRadio"] [role="radiogroup"] {{ gap: 0.4rem; }}
[data-testid="stRadio"] [role="radio"] {{ border-radius: 999px; }}
[data-testid="stExpander"] {{
  border-color: {BORDER}; border-radius: 0.5rem;
}}
[data-testid="stDownloadButton"] button,
[data-testid="stButton"] button {{
  min-height: 2.5rem; border: 1px solid {HAIRLINE}; border-radius: 0.45rem;
  background: {ELEVATED_BG}; transition: background-color 150ms ease, border-color 150ms ease,
  box-shadow 150ms ease;
}}
[data-testid="stButton"] button:hover,
[data-testid="stDownloadButton"] button:hover {{
  border-color: rgba(32,197,216,0.5); background: {SECONDARY_SURFACE};
}}
[data-testid="stButton"] button:focus-visible,
[data-testid="stDownloadButton"] button:focus-visible,
[data-baseweb="select"] > div:focus-within,
[data-testid="stButtonGroup"] [role="radiogroup"]
[aria-label="Benchmark dataset"] button:focus-visible,
[data-testid="stRadio"] input:focus-visible {{
  outline: 2px solid {CYAN}; outline-offset: 2px;
}}
[data-testid="stAlert"] {{ border-radius: 0.5rem; }}
[data-testid="stVerticalBlock"] {{ gap: 0.55rem; min-width: 0; }}
.st-key-aero-triage-strip .aero-zone-eyebrow {{
  margin: 0 0 0.35rem; font-size: 0.6875rem; line-height: 1.35;
}}
[data-testid="stExpander"] {{
  border: 1px solid {HAIRLINE}; border-radius: 0.52rem;
  background: rgba(10,21,37,0.42); transition: border-color 150ms ease;
}}
[data-testid="stExpander"]:hover {{ border-color: rgba(148,163,184,0.26); }}
[data-testid="stExpander"] summary {{ min-height: 2.75rem; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background-color: {CYAN}; }}
[data-testid="stButtonGroup"] [role="radiogroup"][aria-label="Benchmark dataset"] {{
  display: flex; flex-wrap: nowrap; gap: 0.2rem;
  border: 1px solid {HAIRLINE}; border-radius: 999px;
  background: {SUNKEN_BG}; padding: 0.15rem;
}}
[data-testid="stButtonGroup"] [role="radiogroup"][aria-label="Benchmark dataset"] button {{
  min-width: 4rem; min-height: 2.75rem; border: 1px solid transparent;
  border-radius: 999px; background: transparent; color: {SECONDARY_TEXT};
  transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
}}
[data-testid="stButtonGroup"] [role="radiogroup"][aria-label="Benchmark dataset"]
button[data-selected="true"] {{
  background: rgba(32,197,216,0.12); color: {PRIMARY_TEXT};
}}
[data-testid="stSegmentedControl"] button {{ min-height: 2.75rem; }}
.aero-command-context {{ display: flex; flex-direction: column; gap: 0.4rem; min-width: 0; }}
.aero-regime-badge {{
  display: inline-flex; align-items: center; align-self: flex-start;
  min-height: 1.6rem; padding: 0.22rem 0.58rem;
  border: 1px solid {HAIRLINE}; border-radius: 999px;
  background: {SUNKEN_BG}; color: {SECONDARY_TEXT};
  font-size: 0.67rem; font-weight: 650; letter-spacing: 0.02em;
}}
.aero-regime-badge.fd002 {{ border-color: rgba(75,141,255,0.32); color: #B5C9E6; }}
.aero-regime-badge.fd003 {{ border-color: rgba(149,120,232,0.36); color: #C9B9F1; }}
.aero-topbar-item {{ display: inline-flex; align-items: center; gap: 0.25rem; }}
.aero-kpi-label {{ font-size: 0.68rem; }}
.aero-kpi-icon {{ color: var(--aero-accent, {CYAN}); }}
.aero-page-header-copy, .aero-page-header-sources, .aero-chart-description {{
  min-width: 0; overflow-wrap: anywhere;
}}
[data-testid="stMain"], [data-testid="stAppViewContainer"],
[data-testid="stMainBlockContainer"], [data-testid="stVerticalBlockBorderWrapper"] {{
  min-width: 0; max-width: 100%;
}}
.stTable, [data-testid="stTable"], [data-testid="stDataFrame"] {{
  max-width: 100%; overflow-x: auto;
}}
[data-testid="stDataFrame"] [role="grid"] {{ max-width: 100%; }}
[data-testid="stMarkdownContainer"] pre,
[data-testid="stJson"] {{ max-width: 100%; overflow-x: auto; }}
[data-testid="stMarkdownContainer"] code,
.aero-metadata-value, .aero-freshness {{ overflow-wrap: anywhere; }}

[data-testid="stMetric"] {{
  box-sizing: border-box; display: flex; flex-direction: column; align-items: flex-start;
  justify-content: flex-start; height: 100%; min-height: 6rem; padding: 0.75rem 0.82rem;
  border: 1px solid {HAIRLINE}; border-left: 2px solid {CYAN}; border-radius: 8px;
  background: {ELEVATED_BG}; box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}}
[data-testid="stMetricLabel"] {{
  color: {SECONDARY_TEXT}; font-size: 0.65625rem; font-weight: 700;
  letter-spacing: 0.08em; line-height: 1.35; text-transform: uppercase;
}}
[data-testid="stMetricLabel"] p {{ color: inherit; font-size: inherit; }}
[data-testid="stMetricValue"] {{
  color: {PRIMARY_TEXT}; font-size: clamp(1.2rem, 2vw, 1.8rem);
  font-weight: 720; line-height: 1.15; font-variant-numeric: tabular-nums;
}}
[data-testid="stMetricDelta"] {{
  display: inline-flex; align-items: center; margin-top: 0.35rem; padding: 0.12rem 0.42rem;
  border: 1px solid {HAIRLINE}; border-radius: 999px;
  background: {SUNKEN_BG}; font-size: 0.65625rem; font-variant-numeric: tabular-nums;
}}
[data-testid="stDataFrame"], [data-testid="stTable"], .stTable {{
  box-sizing: border-box; border: 1px solid {HAIRLINE}; border-radius: 8px;
  background: {ELEVATED_BG};
}}
[data-testid="stTable"] table {{ border-collapse: separate; border-spacing: 0; }}
[data-testid="stTable"] th {{
  border-bottom: 1px solid {HAIRLINE}; background: {SUNKEN_BG};
  color: {PRIMARY_TEXT}; font-size: 0.65625rem; letter-spacing: 0.06em;
  text-transform: uppercase;
}}
[data-testid="stTable"] td {{ border-color: {HAIRLINE}; color: {PRIMARY_TEXT}; }}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  width: 100%; justify-content: stretch; border-bottom: 1px solid {HAIRLINE};
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
  flex: 1 1 0; justify-content: center; border-bottom: 2px solid transparent;
}}
[data-testid="stTabs"] [aria-selected="true"] {{
  color: {PRIMARY_TEXT}; border-bottom-color: {CYAN};
}}
[data-testid="stExpander"] {{
  border: 1px solid {HAIRLINE}; border-radius: 8px; background: {ELEVATED_BG};
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}}
[data-testid="stAlert"] {{
  border: 1px solid {HAIRLINE}; border-radius: 8px; background: {ELEVATED_BG};
}}
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button {{
  border-radius: 8px;
}}
[data-testid="stRadio"] [role="radio"],
[data-testid="stSegmentedControl"] button,
[data-testid="stButtonGroup"] button {{
  border-radius: 8px;
}}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {{
  background: {CYAN}; border: 2px solid {MAIN_BG}; box-shadow: 0 0 0 1px {CYAN};
}}
[data-testid="stHorizontalBlock"] {{ align-items: stretch; }}
[data-testid="stColumn"] {{ min-width: 0 !important; }}
.aero-kpi-card {{ height: 100%; }}
.aero-section-header {{
  margin: 0.8rem 0 0.35rem; color: {PRIMARY_TEXT}; font-size: 0.65625rem;
  font-weight: 750; letter-spacing: 0.08em; line-height: 1.4; text-transform: uppercase;
}}
.aero-chart-description {{
  overflow: hidden; color: #8FA3BF; font-size: 0.6875rem;
  line-height: 1.4; text-overflow: ellipsis; white-space: nowrap;
}}
.aero-nav-group {{
  margin: 0.85rem 0 0.3rem; color: #8FA3BF;
  font-size: 0.65625rem; font-weight: 750; letter-spacing: 0.1em;
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
  min-height: 2.75rem; border-radius: 8px; border: 1px solid transparent;
}}
[data-testid="stSidebar"] a[aria-current="page"] {{
  border-left: 2px solid {CYAN}; background: rgba(32,197,216,0.08);
}}
[data-testid="stMain"], [data-testid="stAppViewContainer"] {{
  min-width: 0; max-width: 100%; overflow-x: clip;
}}
.st-key-ac-row3-grid [data-testid="stHorizontalBlock"] {{
  display: flex; align-items: stretch; gap: 12px;
}}
.st-key-ac-row3-grid [data-testid="stColumn"] {{
  display: flex; min-width: 0 !important;
}}
.st-key-ac-row3-left, .st-key-ac-row3-center, .st-key-ac-row3-right {{
  flex: 1 1 auto; height: 100%; min-height: 390px;
}}
.st-key-ac-row3-left [data-testid="stVerticalBlock"],
.st-key-ac-row3-center [data-testid="stVerticalBlock"],
.st-key-ac-row3-right [data-testid="stVerticalBlock"] {{
  display: flex; flex: 1 1 auto; flex-direction: column; height: 100%; min-height: 0;
}}
.ac-row3-footer {{
  flex: 0 0 auto; margin-top: auto; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap;
}}
.ac-row3-heading {{ flex-wrap: nowrap; }}
.ac-row3-heading .ac-row3-title {{
  min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}
.ac-inline-legend {{ flex-wrap: nowrap; }}
.ac-sensor-title {{ font-size: 0.64rem; letter-spacing: 0.035em; }}
.ac-channel-legend {{ margin-top: 6px; }}
.st-key-ac-row3-sensor-chart {{ margin-top: 8px; }}
.st-key-ac-row3-cutaway {{ display: flex; flex: 1 1 auto; min-height: 0; }}
.st-key-ac-row3-cutaway .ac-cutaway-well {{ width: 100%; height: auto; min-height: 0; }}
.st-key-ac-row3-cutaway .ac-cutaway-svg {{
  width: 100%; height: auto; max-height: 215px; object-fit: contain;
}}

@media (min-width: 1440px) {{
  [data-testid="stMainBlockContainer"] {{ max-width: 1520px; }}
}}
@media (min-width: 1100px) {{
  .ac-row2-grid {{ grid-template-columns: 1.2fr repeat(3, minmax(0, 1fr)); }}
  .st-key-ac-row3-grid [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; }}
  .st-key-ac-row3-left, .st-key-ac-row3-center, .st-key-ac-row3-right {{
    display: flex; flex-direction: column; height: 410px; min-height: 410px;
  }}
}}
@media (max-width: 1099px) {{
  .st-key-ac-row3-left, .st-key-ac-row3-center, .st-key-ac-row3-right {{
    height: auto; min-height: 0;
  }}
}}
@media (min-width: 1024px) and (max-width: 1099px) {{
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
    flex: 1 1 calc(50% - 0.5rem) !important;
    width: calc(50% - 0.5rem) !important; max-width: calc(50% - 0.5rem) !important;
  }}
  .st-key-ac-row3-grid [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
}}
@media (min-width: 640px) and (max-width: 1023px) {{
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
    flex: 1 1 calc(50% - 0.5rem) !important;
    width: calc(50% - 0.5rem) !important; max-width: calc(50% - 0.5rem) !important;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    min-width: 0 !important;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
    flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important;
    order: 1;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {{
    order: 2;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {{
    order: 3;
  }}
  .ac-row2-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .st-key-ac-row3-right
  {{ flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important; }}
  .st-key-ac-row3-grid [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
}}
@media (min-width: 1024px) and (max-width: 1439px) {{
  [data-testid="stMainBlockContainer"] {{ padding-left: 1.25rem; padding-right: 1.25rem; }}
}}
@media (max-width: 639px) {{
  html, body {{ max-width: 100%; overflow-x: hidden; }}
  [data-testid="stSelectbox"] [data-baseweb="select"] > div,
  [data-testid="stNumberInput"] input,
  [data-testid="stTextInput"] input,
  [data-testid="stDateInput"] input,
  [data-testid="stRadio"] label,
  [data-testid="stRadio"] [role="radio"],
  [data-testid="stButton"] button,
  [data-testid="stDownloadButton"] button,
  [data-testid="stSegmentedControl"] button {{ min-height: 44px; }}
  [data-testid="stMetric"], .aero-kpi-card, .aero-insight-card,
  .aero-metadata-item {{ height: auto; }}
  .ac-row2-grid {{ grid-template-columns: minmax(0, 1fr); gap: 0.65rem; }}
  .ac-row2-card {{ height: auto; min-height: 158px; overflow: visible; }}
  .ac-rul-content {{ grid-template-columns: 6.5rem minmax(0, 1fr); }}
  .ac-rul-gauge {{ width: 6.5rem; }}
  .ac-row3-heading {{ align-items: flex-start; flex-direction: column; }}
  .ac-inline-legend {{ justify-content: flex-start; }}
  .st-key-ac-row3-grid [data-testid="stHorizontalBlock"] {{ flex-direction: column; }}
  .st-key-ac-row3-left, .st-key-ac-row3-center, .st-key-ac-row3-right {{
    height: auto; min-height: 0;
  }}
  .st-key-ac-row3-left [data-testid="stVerticalBlock"],
  .st-key-ac-row3-center [data-testid="stVerticalBlock"],
  .st-key-ac-row3-right [data-testid="stVerticalBlock"] {{ height: auto; }}
  .st-key-ac-row3-cutaway .ac-cutaway-well {{ height: 220px; }}
  .st-key-ac-row3-cutaway .ac-cutaway-image,
  .st-key-ac-row3-cutaway .ac-cutaway-svg {{ height: 200px; }}
  .aero-topbar {{
    display: grid; grid-template-columns: minmax(0,1fr); gap: 0.35rem;
    min-height: 0; padding: 0.5rem 0.6rem;
  }}
  .aero-topbar-brand {{ white-space: normal; font-size: 0.64rem; }}
  .aero-topbar-meta {{
    display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 0.32rem;
  }}
  .aero-topbar-item {{ white-space: normal; min-width: 0; line-height: 1.25; }}
  .aero-topbar-item:last-child {{ grid-column: 1 / -1; }}
  .aero-page-header {{ flex-direction: column; gap: 0.6rem; }}
  .st-key-aero-command-header
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] {{
    flex-direction: column; align-items: stretch;
  }}
  .st-key-aero-command-header
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    flex-basis: 100% !important; width: 100% !important; max-width: 100% !important;
  }}
  .st-key-aero-command-header [data-testid="stButtonGroup"] {{
    flex: 0 0 auto; max-width: 100%;
  }}
  .st-key-aero-command-header
  [data-testid="stColumn"] [data-testid="stHorizontalBlock"]
  > [data-testid="stColumn"]:first-child {{
    flex: 1.4 1 0% !important; min-width: 0 !important;
  }}
  .st-key-aero-command-header
  [data-testid="stColumn"] [data-testid="stHorizontalBlock"]
  > [data-testid="stColumn"]:nth-child(2) {{
    flex: 1.4 1 0% !important; min-width: 0 !important;
  }}
  .st-key-aero-command-header
  [data-testid="stColumn"] [data-testid="stHorizontalBlock"]
  > [data-testid="stColumn"]:nth-child(3) {{
    flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important;
    min-width: 0 !important;
  }}
  .st-key-aero-command-header .aero-regime-badge {{
    font-size: 0.6rem; line-height: 1.2;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
    order: 1;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {{
    order: 2;
  }}
  .st-key-aero-cockpit-grid
  > [data-testid="stLayoutWrapper"]
  > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {{
    order: 3;
  }}
  .aero-triage-card, .ac-driver-card {{
    height: auto; min-height: 158px;
  }}
  .ac-cutaway-well {{ height: 220px; }}
  .ac-cutaway-image, .ac-cutaway-svg {{ height: 180px; }}
  [data-testid="stPlotlyChart"] {{ min-width: 0; }}
  .aero-page-header-sources {{ justify-content: flex-start; }}
  [data-testid="stSidebar"] {{
    min-width: min(17rem, 88vw) !important;
    max-width: min(17rem, 88vw) !important;
  }}
  [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
    min-height: 2.75rem; padding: 0.58rem;
  }}
  [data-testid="stMainBlockContainer"] {{ padding: 1rem 0.65rem 1.5rem; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
    flex: 1 1 100% !important; width: 100% !important;
    max-width: 100% !important; min-width: 0 !important;
  }}
  [data-testid="stDownloadButton"] button,
  [data-testid="stButton"] button {{ min-height: 2.75rem; }}
  [data-testid="stTabs"] [data-baseweb="tab"] {{ min-height: 2.75rem; padding: 0.55rem 0.68rem; }}
  .aero-kpi-value {{ font-size: clamp(1.4rem, 6vw, 1.8rem); }}
  .aero-kpi-card {{ min-height: 5.5rem; }}
  .aero-command-context {{ width: 100%; }}
  [data-testid="stButtonGroup"] {{ width: 100%; }}
  [data-testid="stButtonGroup"] [role="radiogroup"][aria-label="Benchmark dataset"] button {{
    flex: 1 1 50%; min-height: 2.75rem; padding-inline: 0.4rem;
  }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    scroll-behavior: auto !important;
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }}
}}
h1 {{
  color: {PRIMARY_TEXT}; font-size: clamp(1.7rem, 2.15vw, 2.25rem);
  letter-spacing: -0.035em; line-height: 1.15;
}}
h2, h3 {{ color: {PRIMARY_TEXT}; }}
p, li {{ line-height: 1.5; }}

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
