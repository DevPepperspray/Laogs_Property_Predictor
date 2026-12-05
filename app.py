import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Lagos Prime-Residential Property Predictor", page_icon="🏠", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ configuration
REGIONS = {
    "Island": {
        "file": "fitted_models_island.pkl",
        "types": ["Detached", "Semi-detached", "Apartment/flat"],
        "corridors": {"Lekki Phase 1": (6.4478, 3.4723), "Victoria Island": (6.4281, 3.4219), "Ikoyi": (6.4549, 3.4346)},
    },
    "Mainland": {
        "file": "fitted_models_mainland.pkl",
        "types": ["2 Bedroom", "3 Bedroom"],
        "corridors": {"Yaba": (6.5095, 3.3711), "Ikeja": (6.6018, 3.3515), "Surulere": (6.5010, 3.3569)},
    },
}
# key: (label, unit, default (2026 preliminary), min, max, step)
VARS = {
    "inflation_annual_avg_pct": ("Inflation rate", "%", 22.0, 5.0, 40.0, 0.5),
    "exchange_rate_ngn_usd_annual_avg": ("Exchange rate", "₦/$", 1580.0, 200.0, 3000.0, 10.0),
    "mpr_year_end_pct": ("Interest rate (MPR)", "%", 26.5, 8.0, 35.0, 0.25),
    "real_gdp_growth_pct": ("Real GDP growth", "%", 4.0, -5.0, 8.0, 0.1),
}
HELP = {
    "inflation_annual_avg_pct": "How fast prices rise in a year, on average.",
    "exchange_rate_ngn_usd_annual_avg": "How many naira buy one US dollar (yearly average).",
    "mpr_year_end_pct": "MPR is the Monetary Policy Rate, the Central Bank's benchmark interest rate. It sets how expensive borrowing is.",
    "real_gdp_growth_pct": "How fast the whole economy is growing, after removing the effect of inflation.",
}
# MAPE upper limit, band, what it means, colour
BANDS = [
    (10, "Highly accurate", "Precision-grade", "#2e7d4f"),
    (20, "Good", "Useful for planning", "#6a8f2e"),
    (50, "Reasonable", "Directionally useful, not precise", "#3a6ea5"),
    (float("inf"), "Inaccurate", "Not useful", "#b3412f"),
]

CHART_CFG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, [data-testid="stAppViewContainer"] {font-family:'Roboto','Helvetica Neue',Arial,sans-serif;}
#MainMenu, footer {visibility:hidden;}
.stApp {background:#f6f6f3;}
header[data-testid="stHeader"] {background:#f6f6f3;}
.block-container {padding-top:4.2rem; padding-bottom:3rem; max-width:1100px;}
/* top bar + title */
.bar {display:flex; align-items:center; gap:12px; padding:0 0 16px 0; margin:0 0 30px 0; border-bottom:1px solid #dcddd6; color:#1f2a2e; font-size:1.05rem;}
.bar svg {color:#14665a; flex:none;}
h1.title {font-size:2.6rem; font-weight:500; line-height:1.15; letter-spacing:-.01em; color:#1f2a2e; margin:0 0 16px 0; padding:0;}
p.lead {font-size:1.12rem; color:#5b6660; line-height:1.6; max-width:640px; margin:0 0 26px 0;}
@media (max-width:640px) {h1.title {font-size:2.1rem;} p.lead {font-size:1.05rem;} .block-container {padding-left:1.1rem; padding-right:1.1rem;}}
/* how-to box */
[data-testid="stExpander"] {background:#fff; border:1px solid #dcddd6 !important; border-radius:8px; box-shadow:none;}
[data-testid="stExpander"] summary {font-size:1.05rem; color:#1f2a2e;}
/* tabs: plain underlined, active in green */
[role="tablist"], div[data-baseweb="tab-list"] {gap:30px !important; border-bottom:1px solid #dcddd6 !important; padding:0 !important; margin:26px 0 24px 0 !important;}
[data-testid="stTab"], button[data-baseweb="tab"] {padding:12px 2px !important; background:transparent !important; border:0 !important; box-shadow:none !important;}
[data-testid="stTab"] p, button[data-baseweb="tab"] p {font-size:1.12rem !important; font-weight:500 !important; color:#5b6660 !important; margin:0;}
[data-testid="stTab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] p {color:#14665a !important; font-weight:700 !important;}
.react-aria-SelectionIndicator, div[data-baseweb="tab-highlight"] {background:#14665a !important; height:3px !important;}
div[data-baseweb="tab-border"] {display:none !important;}
/* form card */
[data-testid="stForm"] {background:#fff; border:1px solid #dcddd6; border-radius:8px; padding:14px 18px 18px 18px;}
.sec {font-size:1.2rem; font-weight:500; color:#1f2a2e; margin:0 0 6px 0;}
.small {font-size:.95rem; color:#5b6660; margin:0 0 6px 0;}
hr.row {border:0; border-top:1px solid #e4e4de; margin:4px 0 8px 0;}
.stFormSubmitButton button {background:#14665a; border:0; border-radius:8px; min-height:3.1rem; font-size:1.08rem; font-weight:500; color:#fff;}
.stFormSubmitButton button:hover {background:#0f5247; color:#fff;}
/* map: static, flat */
[data-testid="stDeckGlJsonChart"] {pointer-events:none; border:1px solid #dcddd6; border-radius:8px; overflow:hidden;}
.mapboxgl-ctrl-top-right, .mapboxgl-ctrl-group, .maplibregl-ctrl-group {display:none !important;}
/* result cards */
.kpi {background:#fff; border:1px solid #dcddd6; border-left:4px solid var(--c,#14665a); border-radius:8px; padding:18px 22px;}
.kpi .t {font-size:.95rem; color:#5b6660; font-weight:500;}
.kpi .v {font-size:2.05rem; font-weight:500; color:#1f2a2e; letter-spacing:-.01em; margin:2px 0 4px 0;}
.kpi .r {font-size:.95rem; color:#3b4640;}
.pill {display:inline-block; padding:4px 10px; border-radius:4px; font-size:.82rem; font-weight:500; color:#fff; background:var(--c,#64748b); margin-top:10px;}
.mean {font-size:.88rem; color:#5b6660; margin-top:6px;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ model code
class OLS:
    """Ordinary least squares with prediction intervals (matches the study's statsmodels fits)."""

    def __init__(self, d, y, xs):
        self.xs = list(xs)
        X = np.column_stack([np.ones(len(d))] + [d[c].values.astype(float) for c in self.xs])
        Y = d[y].values.astype(float)
        self.n, self.k = X.shape
        self.XtXi = np.linalg.pinv(X.T @ X)
        self.b = self.XtXi @ X.T @ Y
        self.fitted = X @ self.b
        res = Y - self.fitted
        self.df = self.n - self.k
        self.s2 = float(res @ res / self.df)
        tss = float(((Y - Y.mean()) ** 2).sum())
        self.r2 = 1 - float(res @ res) / tss
        self.adj = 1 - (1 - self.r2) * (self.n - 1) / self.df

    def predict(self, x, alpha=0.05):
        v = np.r_[1.0, [float(x[c]) for c in self.xs]]
        m = float(v @ self.b)
        se = np.sqrt(self.s2 * (1 + v @ self.XtXi @ v))
        t = stats.t.ppf(1 - alpha / 2, self.df)
        return m, m - t * se, m + t * se


def loyo_mape(d, y, xs):
    """Leave-one-year-out MAPE: drop every row of one year, refit, predict that year, average the % errors."""
    errs = []
    for yr in sorted(d.year.unique()):
        m = OLS(d[d.year != yr], y, xs)
        errs += [abs(m.predict(r)[0] - r[y]) / r[y] * 100 for _, r in d[d.year == yr].iterrows()]
    return float(np.mean(errs))


def band(m):
    for lim, name, meaning, col in BANDS:
        if m < lim:
            return name, meaning, col


def money(v, per_m2=False):
    v = max(v, 0)
    s = f"₦{v/1e6:,.2f}m" if v >= 1e6 else f"₦{v:,.0f}"
    return s + ("/m²" if per_m2 else "")


@st.cache_resource(show_spinner=False)
def load_region(fname):
    """Load only the data tables from the pickle (the app refits the models so variables can be switched off)."""
    path = os.path.join(HERE, fname)
    if not os.path.exists(path):
        return None, "missing"
    try:
        with open(path, "rb") as f:
            o = pickle.load(f)
        need = ["rent_yr", "cost_yr", "rent_xs", "cost_xs"]
        miss = [k for k in need if k not in o]
        if miss:
            return None, f"The file is missing: {', '.join(miss)}"
        return {k: o[k] for k in need + ["macro", "cv_tbl", "cagr_tbl"] if k in o}, None
    except Exception as e:  # typically a statsmodels version mismatch
        return None, f"{type(e).__name__}: {e}"


def run_models(data, types, xs_rent, xs_cost, x):
    out = {}
    for t in types:
        out[t] = {}
        for kind, df, y, xs in (("rent", data["rent_yr"], "rent_ngn", xs_rent), ("cost", data["cost_yr"], "cost_ngn_m2", xs_cost)):
            d = df[df.property_type == t].sort_values("year").reset_index(drop=True)
            pooled = OLS(d, y, xs)  # all observations: R-squared and sample size
            # Corridors in one year share identical macro values, so year means give the same coefficients but an honest
            # interval (the effective sample is the number of years, not years x corridors).
            g = d.groupby("year")[[y] + list(xs)].mean().reset_index()
            m = OLS(g, y, xs)
            p, lo, hi = m.predict(x)
            flags = []
            for c in xs:
                lo_c, hi_c = d[c].min(), d[c].max()
                pad = 0.05 * (hi_c - lo_c)
                if not lo_c - pad <= x[c] <= hi_c + pad:
                    flags.append(VARS[c][0])
            out[t][kind] = dict(p=p, lo=max(lo, 0), hi=hi, mape=loyo_mape(d, y, xs), r2=pooled.r2, n=pooled.n, ny=len(g),
                                years=g.year.tolist(), actual=g[y].tolist(), fitted=m.fitted.tolist(), flags=flags, xs=xs)
    return out


# ------------------------------------------------------------------ UI pieces
def kpi(title, r, per_m2):
    name, meaning, col = band(r["mape"])
    st.markdown(
        f"""<div class="kpi" style="--c:{col}"><div class="t">{title}</div><div class="v">{money(r['p'], per_m2)}</div>
        <div class="r" title="About 95 in 100 outcomes would fall inside this range if past patterns continue.">Likely range: <b>{money(r['lo'], per_m2)}</b> to <b>{money(r['hi'], per_m2)}</b></div>
        <span class="pill" style="--c:{col}" title="Average error (MAPE): how far off the model was, on average, when tested on past years it had not seen.">{name} · average error {r['mape']:.1f}%</span><div class="mean">{meaning}</div></div>""",
        unsafe_allow_html=True,
    )


def history_chart(r, title, per_m2=False):
    top = max(r["actual"] + [r["hi"]])
    scale, unit = (1e6, "₦ million") if top >= 1e6 else (1e3, "₦ thousand")
    unit += " per m²" if per_m2 else ""
    yrs = [str(y) for y in r["years"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yrs, y=np.array(r["actual"]) / scale, name="Actual (past)", mode="lines+markers", line=dict(color="#1f2a2e", width=2.5)))
    fig.add_trace(go.Scatter(x=yrs, y=np.array(r["fitted"]) / scale, name="Model estimate (past)", mode="lines", line=dict(color="#14665a", dash="dash")))
    fig.add_trace(go.Scatter(x=["Scenario"], y=[r["p"] / scale], name="Your scenario (likely range)", mode="markers",
                             marker=dict(color="#b45309", size=13, symbol="diamond"),
                             error_y=dict(type="data", symmetric=False, array=[(r["hi"] - r["p"]) / scale], arrayminus=[(r["p"] - r["lo"]) / scale], color="#b45309", thickness=2)))
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=360, margin=dict(l=10, r=10, t=45, b=80),
                      yaxis_title=unit, legend=dict(orientation="h", y=-0.18, yanchor="top"), plot_bgcolor="#fff", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Roboto, Arial, sans-serif", color="#1f2a2e"))
    fig.update_yaxes(gridcolor="#e2e8f0", fixedrange=True)
    fig.update_xaxes(fixedrange=True, type="category", tickmode="array", tickvals=yrs[::2] + ["Scenario"], tickangle=0, tickfont=dict(size=11))
    fig.update_layout(dragmode=False)
    return fig


LABELS = {  # corridor: (x offset px, y offset px, anchor); centred above/below so labels never leave the map
    "Lekki Phase 1": (0, 22, "middle"), "Ikoyi": (0, -22, "middle"), "Victoria Island": (0, 22, "middle"),
    "Yaba": (0, -22, "middle"), "Surulere": (0, 22, "middle"), "Ikeja": (0, -22, "middle"),
}


def region_map(cfg):
    rows = []
    for k, v in cfg["corridors"].items():
        ox, oy, anc = LABELS.get(k, (0, -22, "middle"))
        rows.append({"name": k, "lat": v[0], "lon": v[1], "off": [ox, oy], "anchor": anc})
    df = pd.DataFrame(rows)
    layers = [
        pdk.Layer("ScatterplotLayer", df, get_position="[lon, lat]", get_radius=550, get_fill_color=[15, 118, 110, 220]),
        pdk.Layer("TextLayer", df, get_position="[lon, lat]", get_text="name", get_size=13, get_color=[11, 37, 69],
                  get_pixel_offset="off", get_text_anchor="anchor", get_alignment_baseline="'center'"),
    ]
    view = pdk.ViewState(latitude=float(df.lat.mean()), longitude=float(df.lon.mean()), zoom=10.4)
    return pdk.Deck(layers=layers, initial_view_state=view, map_style=None,
                    views=[pdk.View(type="MapView", controller=False)])  # controller off: map cannot be dragged or zoomed


def render_region(rk, cfg):
    data, err = load_region(cfg["file"])
    left, right = st.columns([1.1, 1], gap="large")

    with right:
        st.markdown(f'<p class="sec">{rk} corridors</p>', unsafe_allow_html=True)
        st.pydeck_chart(region_map(cfg), height=330, key=f"map_{rk}")
        st.caption(" · ".join(cfg["corridors"]) + ". Map for reference.")

    if data is None:
        with left:
            if err == "missing":
                st.info(f"The {rk} model is not installed yet. Add `{cfg['file']}` next to `app.py` and this tab activates.")
            else:
                st.error(f"Could not read `{cfg['file']}`. {err}")
        return

    present = data["rent_yr"].property_type.unique().tolist()
    types = [t for t in cfg["types"] if t in present] + [t for t in present if t not in cfg["types"]]

    with left:
        with st.form(f"form_{rk}"):
            st.markdown('<p class="sec">1. Property type</p>', unsafe_allow_html=True)
            ptype = st.radio("Property type", types, horizontal=True, label_visibility="collapsed", key=f"{rk}_type", format_func=lambda t: t.replace("/", " / "))
            st.markdown('<p class="sec" style="margin-top:14px">2. Macroeconomic scenario</p>'
                        '<p class="small">Uncheck a variable to leave it out of the prediction.</p>', unsafe_allow_html=True)
            cost_excl = set(VARS) - set(data["cost_xs"])
            inc, vals = {}, {}
            for i, (k, (label, unit, dflt, lo, hi, step)) in enumerate(VARS.items()):
                if i:
                    st.markdown('<hr class="row">', unsafe_allow_html=True)
                c1, c2 = st.columns([1.6, 2])
                suffix = " (rent only)" if k in cost_excl else ""
                inc[k] = c1.checkbox(f"{label}{suffix}", value=True, key=f"{rk}_inc_{k}",
                                     help=HELP[k] + (" Used for the rent estimate only; the cost estimate does not use it in this model." if k in cost_excl else ""))
                vals[k] = c2.slider(f"{label} ({unit})", float(lo), float(hi), float(dflt), float(step), key=f"{rk}_val_{k}", label_visibility="collapsed",
                                    format=(f"%.2f {unit.replace('%', '%%')}" if step < 0.5 else f"%.1f {unit.replace('%', '%%')}" if step < 10 else f"%.0f {unit}"))
            st.markdown('<p class="sec" style="margin-top:6px">3. Get predictions</p>', unsafe_allow_html=True)
            go_btn = st.form_submit_button("Predict", type="primary", width="stretch")

    if go_btn:
        xs_rent = [k for k in data["rent_xs"] if inc[k]]
        xs_cost = [k for k in data["cost_xs"] if inc[k]]
        if not xs_rent or not xs_cost:
            st.error("Keep at least one variable ticked for each model. If the cost model excludes the exchange rate, tick inflation, MPR or GDP.")
        else:
            st.session_state[f"res_{rk}"] = dict(ptype=ptype, res=run_models(data, types, xs_rent, xs_cost, vals))

    S = st.session_state.get(f"res_{rk}")
    if not S:
        return

    R = S["res"][S["ptype"]]
    st.markdown(f'<p class="sec" style="margin-top:22px;font-size:1.25rem">{S["ptype"]} · {rk}</p>', unsafe_allow_html=True)
    k1, k2 = st.columns(2, gap="large")
    with k1:
        kpi("Annual rental value", R["rent"], False)
    with k2:
        kpi("Construction cost", R["cost"], True)

    st.caption("**Likely range:** where the value would probably fall (about 95 in 100 times) if past patterns continue. "
               "**Average error:** how far off the model was, on average, when tested on past years it had not seen. Lower is better.")
    out_of_range = sorted(set(R["rent"]["flags"] + R["cost"]["flags"]))
    if out_of_range:
        st.caption(f"Caution: {', '.join(out_of_range)} is outside the values the model learned from (2016 to 2025), so treat these results with extra care.")

    c1, c2 = st.columns(2, gap="large")
    c1.plotly_chart(history_chart(R["rent"], "Annual rent: history vs your scenario"), width="stretch", key=f"h1_{rk}", config=CHART_CFG)
    c2.plotly_chart(history_chart(R["cost"], "Construction cost: history vs your scenario", True), width="stretch", key=f"h2_{rk}", config=CHART_CFG)

    rows = []
    for t, v in S["res"].items():
        rows.append({"Property type": t, "Annual rent (₦)": round(v["rent"]["p"]), "Rent likely low": round(v["rent"]["lo"]), "Rent likely high": round(v["rent"]["hi"]),
                     "Rent avg error (%)": round(v["rent"]["mape"], 1), "Cost (₦/m²)": round(v["cost"]["p"]), "Cost likely low": round(v["cost"]["lo"]),
                     "Cost likely high": round(v["cost"]["hi"]), "Cost avg error (%)": round(v["cost"]["mape"], 1)})
    tbl = pd.DataFrame(rows)
    with st.expander("Details and all property types"):
        st.dataframe(tbl, width="stretch", hide_index=True)
        st.caption(f"Variables used. Rent: {', '.join(VARS[x][0] for x in R['rent']['xs'])}. Cost: {', '.join(VARS[x][0] for x in R['cost']['xs'])}.")
        st.caption(f"How closely the model fits past data (R², where 1 is perfect): rent {R['rent']['r2']:.2f}, cost {R['cost']['r2']:.2f}. "
                   f"Each model learned from {R['rent']['n']} data points.")
        st.download_button("Download results (CSV)", tbl.to_csv(index=False).encode(), f"lagos_{rk.lower()}_predictions.csv", "text/csv", key=f"dl_{rk}")


# ------------------------------------------------------------------ page
st.markdown(
    """<div class="bar"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4 21V6l8-3v18M12 9l8 2v10M3 21h18M7.5 8h1M7.5 12h1M7.5 16h1M15.5 14h1M15.5 18h1"/></svg><span>Lagos property research</span></div>
    <h1 class="title">Lagos Prime Residential Property Predictor</h1>
    <p class="lead">Explore how changes in the economy could affect construction costs and annual rents in prime Lagos neighbourhoods.</p>""",
    unsafe_allow_html=True,
)

with st.expander("How to use this tool", expanded=False):
    st.markdown(
        "1. Choose the **Island** or **Mainland** tab, then a property type.\n"
        "2. Set the macroeconomic scenario. Tick or untick variables to test a simpler model.\n"
        "3. Press **Predict**.\n"
        "4. Read the result with its likely range and accuracy band, which tell you how much to trust it.\n\n"
        "**Accuracy bands** are based on the model's *average error*: how far off it was, on average, when tested on past years it had not seen (technically MAPE):\n\n"
        "| Average error | Band | What it means |\n|---|---|---|\n"
        "| <10% | Highly accurate | Precision-grade |\n| 10–20% | Good | Useful for planning |\n"
        "| 20–50% | Reasonable | Directionally useful, not precise |\n| >50% | Inaccurate | Not useful |\n\n"
        "**Scenario**: the economic conditions you set with the sliders. **Likely range**: where the value would probably fall, about 95 in 100 times, if past patterns continue. "
        "Hover over any variable's **?** icon for a plain-English explanation."
    )

tabs = st.tabs(["Island", "Mainland", "Method and data"])
for tab, (rk, cfg) in zip(tabs[:2], REGIONS.items()):
    with tab:
        render_region(rk, cfg)

with tabs[2]:
    st.markdown("**How the models work.** Each property type has a statistical model (linear regression) that links annual rent, and construction cost, "
                "to inflation, the exchange rate, interest rate and economic growth, using yearly data. Untick a variable and the model is rebuilt without it.")
    st.markdown("- Samples are small (about 10 annual points per model), so ranges are wide.\n"
                "- Predictions are regional averages, not corridor-specific.\n"
                "- Outputs are scenario estimates, not valuations or financial advice.")
    for rk, cfg in REGIONS.items():
        d_r, _ = load_region(cfg["file"])
        if not d_r:
            continue
        st.markdown(f"### {rk} data")
        for key, title in (("cv_tbl", "Accuracy: average error (MAPE) when each year is hidden and predicted"), ("cagr_tbl", "Historical growth"), ("macro", "Macroeconomic data and sources")):
            if key in d_r:
                st.markdown(f"**{title}**")
                st.dataframe(d_r[key], width="stretch", hide_index=True)
