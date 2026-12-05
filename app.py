import os
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Lagos Prime-Residential Property Predictor", page_icon="🏠", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ configuration
REGIONS = {
    "Island": {
        "file": "fitted_models.pkl",
        "sub": "Lekki Phase 1 · Victoria Island · Ikoyi",
        "types": ["Detached", "Semi-detached", "Apartment/flat"],
        "corridors": {"Lekki Phase 1": (6.4478, 3.4723), "Victoria Island": (6.4281, 3.4219), "Ikoyi": (6.4549, 3.4346)},
    },
    "Mainland": {
        "file": "fitted_models_mainland.pkl",  # same structure as fitted_models.pkl
        "sub": "Yaba · Ikeja · Surulere",
        "types": ["Detached", "Semi detached", "Terrace", "Apartment/flat"],
        "corridors": {"Yaba": (6.5095, 3.3711), "Ikeja": (6.6018, 3.3515), "Surulere": (6.5010, 3.3569)},
    },
}
# key: (label, unit, default (2026 preliminary), min, max, step)
VARS = {
    "inflation_annual_avg_pct": ("Inflation rate", "%", 22.0, 5.0, 40.0, 0.5),
    "exchange_rate_ngn_usd_annual_avg": ("Exchange rate", "₦/$", 1580.0, 200.0, 3000.0, 10.0),
    "mpr_year_end_pct": ("Monetary Policy Rate", "%", 26.5, 8.0, 35.0, 0.25),
    "real_gdp_growth_pct": ("Real GDP growth", "%", 4.0, -5.0, 8.0, 0.1),
}

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family:'Inter',sans-serif;}
#MainMenu, footer {visibility:hidden;}
.block-container {padding-top:1.6rem; max-width:1240px;}
.hero {background:linear-gradient(120deg,#0b2545 0%,#13446b 60%,#0f766e 100%); color:#fff; padding:34px 38px; border-radius:16px; margin-bottom:22px;}
.hero h1 {font-size:2.05rem; font-weight:800; letter-spacing:-.02em; margin:0 0 8px 0; color:#fff;}
.hero p {margin:0; max-width:760px; opacity:.92; line-height:1.6; font-size:1.02rem;}
.step {background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:16px 18px; height:100%;}
.step b {color:#0f766e; font-size:.78rem; letter-spacing:.08em;}
.step h4 {margin:6px 0 4px 0; font-size:1rem; color:#0b2545;}
.step p {margin:0; font-size:.86rem; color:#475569; line-height:1.5;}
.kpi {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:20px 22px; border-top:4px solid var(--c,#0f766e);}
.kpi .t {font-size:.74rem; text-transform:uppercase; letter-spacing:.09em; color:#64748b; font-weight:600;}
.kpi .v {font-size:2.1rem; font-weight:800; color:#0b2545; letter-spacing:-.02em; margin:4px 0;}
.kpi .r {font-size:.88rem; color:#334155;}
.pill {display:inline-block; padding:4px 11px; border-radius:999px; font-size:.74rem; font-weight:700; color:#fff; background:var(--c,#64748b); margin-top:10px;}
.note {background:#f8fafc; border-left:4px solid var(--c,#0f766e); padding:12px 16px; border-radius:6px; font-size:.9rem; color:#334155; line-height:1.55; margin-top:10px;}
.sec {font-size:1.15rem; font-weight:700; color:#0b2545; margin:26px 0 6px 0;}
.small {font-size:.82rem; color:#64748b;}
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
    """Lewis (1982) MAPE bands -> (Lewis label, plain label, colour)."""
    if m < 10:
        return "Highly accurate", "High confidence", "#15803d"
    if m < 20:
        return "Good", "Good confidence", "#0f766e"
    if m <= 50:
        return "Reasonable", "Directional only", "#d97706"
    return "Inaccurate", "Low reliability", "#b91c1c"


def verdict(m):
    if m < 10:
        return "Strong historical fit. Suitable for planning, using the 95% range."
    if m < 20:
        return "Good historical fit. Use the 95% range as your planning band."
    if m <= 50:
        return (f"Directional only. In past years this model missed by about {m:.0f}% on average, so treat the figure "
                "as a rough guide and plan around the 95% range.")
    return (f"Low reliability. In past years this model missed by about {m:.0f}% on average. Use it to compare "
            "scenarios, not as a price estimate.")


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
        return {k: o[k] for k in need + ["macro", "cv_tbl", "cagr_tbl", "notes"] if k in o}, None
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
                pad = 0.02 * (hi_c - lo_c)
                if not lo_c - pad <= x[c] <= hi_c + pad:
                    flags.append(f"{VARS[c][0]} ({x[c]:g}) is outside the {lo_c:g} to {hi_c:g} range the model was trained on")
            out[t][kind] = dict(p=p, lo=max(lo, 0), hi=hi, mape=loyo_mape(d, y, xs), r2=pooled.r2, adj=pooled.adj, n=pooled.n, ny=len(g),
                                years=g.year.tolist(), actual=g[y].tolist(), fitted=m.fitted.tolist(), flags=flags, xs=xs)
    return out


# ------------------------------------------------------------------ UI pieces
def kpi(title, r, per_m2):
    lewis, plain, col = band(r["mape"])
    spread = (r["hi"] - r["lo"]) / 2 / max(r["p"], 1) * 100
    st.markdown(
        f"""<div class="kpi" style="--c:{col}"><div class="t">{title}</div><div class="v">{money(r['p'], per_m2)}</div>
        <div class="r">95% range: <b>{money(r['lo'], per_m2)}</b> to <b>{money(r['hi'], per_m2)}</b> (about ±{spread:.0f}%)</div>
        <span class="pill" style="--c:{col}">{plain} · past error {r['mape']:.0f}%</span></div>""",
        unsafe_allow_html=True,
    )


def history_chart(r, title, per_m2=False):
    top = max(r["actual"] + [r["hi"]])
    scale, unit = (1e6, "₦ million") if top >= 1e6 else (1e3, "₦ thousand")
    unit += " per m²" if per_m2 else ""
    yrs = [str(y) for y in r["years"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yrs, y=np.array(r["actual"]) / scale, name="Observed", mode="lines+markers", line=dict(color="#0b2545", width=2.5)))
    fig.add_trace(go.Scatter(x=yrs, y=np.array(r["fitted"]) / scale, name="Model fit", mode="lines", line=dict(color="#0f766e", dash="dash")))
    fig.add_trace(go.Scatter(x=["Your scenario"], y=[r["p"] / scale], name="Prediction (95% range)", mode="markers",
                             marker=dict(color="#d97706", size=13, symbol="diamond"),
                             error_y=dict(type="data", symmetric=False, array=[(r["hi"] - r["p"]) / scale], arrayminus=[(r["p"] - r["lo"]) / scale], color="#d97706", thickness=2)))
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=330, margin=dict(l=10, r=10, t=50, b=10),
                      yaxis_title=unit, legend=dict(orientation="h", y=-0.2), plot_bgcolor="#fff", paper_bgcolor="#fff")
    fig.update_yaxes(gridcolor="#e2e8f0")
    return fig


def region_map(cfg):
    df = pd.DataFrame([{"Corridor": k, "lat": v[0], "lon": v[1]} for k, v in cfg["corridors"].items()])
    kw = dict(lat="lat", lon="lon", text="Corridor", hover_name="Corridor", zoom=10.4 if len(df) else 10, height=300)
    try:
        fig = px.scatter_map(df, map_style="open-street-map", **kw)
    except AttributeError:  # older plotly
        fig = px.scatter_mapbox(df, mapbox_style="open-street-map", **kw)
    fig.update_traces(mode="markers+text", textposition="top right", marker=dict(size=17, color="#0f766e"))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig


def render_region(rk, cfg):
    data, err = load_region(cfg["file"])
    left, right = st.columns([1.05, 1], gap="large")

    with right:
        st.markdown("**Corridors covered by this model**")
        st.plotly_chart(region_map(cfg), width="stretch", key=f"map_{rk}")
        st.markdown('<p class="small">The model is estimated on the whole region, so a prediction is a regional average for the property type. '
                    "It does not vary by individual corridor.</p>", unsafe_allow_html=True)

    if data is None:
        with left:
            if err == "missing":
                st.info(f"The {rk} model is not installed yet. Add `{cfg['file']}` (same structure as the Island file) next to `app.py` "
                        f"and this tab activates. Property types: {', '.join(cfg['types'])}.")
            else:
                st.error(f"Could not read `{cfg['file']}`. {err}\n\nIf this mentions statsmodels, install `statsmodels==0.14.4` (see requirements.txt).")
        return

    present = data["rent_yr"].property_type.unique().tolist()
    types = [t for t in cfg["types"] if t in present] + [t for t in present if t not in cfg["types"]]

    with left:
        with st.form(f"form_{rk}"):
            st.markdown("**1. Property type**")
            ptype = st.radio("Property type", types, horizontal=True, label_visibility="collapsed", key=f"{rk}_type")
            st.markdown("**2. Macroeconomic scenario**  \n<span class='small'>Tick a variable to include it, untick to leave it out. "
                        "Move the slider to set your assumption.</span>", unsafe_allow_html=True)
            if data.get("notes"):
                st.caption(data["notes"])
            cost_excl = set(VARS) - set(data["cost_xs"])
            inc, vals = {}, {}
            for k, (label, unit, dflt, lo, hi, step) in VARS.items():
                c1, c2 = st.columns([1.15, 2])
                suffix = " (rent only)" if k in cost_excl else ""
                inc[k] = c1.checkbox(f"{label}{suffix}", value=True, key=f"{rk}_inc_{k}",
                                     help="This region's cost model does not use the exchange rate, because the cost series is backdated through it." if k in cost_excl else None)
                vals[k] = c2.slider(f"{label} ({unit})", float(lo), float(hi), float(dflt), float(step), key=f"{rk}_val_{k}", label_visibility="collapsed",
                                    format="%.2f" if step < 1 else "%.0f" if step >= 10 else "%.1f")
            go_btn = st.form_submit_button("Predict", type="primary", width="stretch")

    if go_btn:
        xs_rent = [k for k in data["rent_xs"] if inc[k]]
        xs_cost = [k for k in data["cost_xs"] if inc[k]]
        if not xs_rent or not xs_cost:
            st.error("Keep at least one variable ticked for each model (if the cost model excludes the exchange rate, tick inflation, MPR or GDP).")
        else:
            st.session_state[f"res_{rk}"] = dict(ptype=ptype, x=dict(vals), xs_rent=xs_rent, xs_cost=xs_cost,
                                                 res=run_models(data, types, xs_rent, xs_cost, vals))

    S = st.session_state.get(f"res_{rk}")
    if not S:
        st.markdown('<div class="note">Set your scenario and press <b>Predict</b>. Results, a reliability rating and history charts will appear here.</div>', unsafe_allow_html=True)
        return

    R = S["res"][S["ptype"]]
    st.markdown(f'<div class="sec">Results: {S["ptype"]} · {rk}</div>', unsafe_allow_html=True)
    k1, k2 = st.columns(2, gap="large")
    with k1:
        kpi("Annual rental value", R["rent"], False)
    with k2:
        kpi("Construction cost", R["cost"], True)

    st.markdown('<div class="sec">How far can you trust this?</div>', unsafe_allow_html=True)
    v1, v2 = st.columns(2, gap="large")
    for col, key, name in ((v1, "rent", "Rent"), (v2, "cost", "Cost")):
        r = R[key]
        _, _, c = band(r["mape"])
        with col:
            st.markdown(f'<div class="note" style="--c:{c}"><b>{name}:</b> {verdict(r["mape"])}<br>'
                        f'<span class="small">Fit on history: R² {r["r2"]:.2f} (adjusted {r["adj"]:.2f}) from {r["n"]} observations covering {r["ny"]} years. '
                        f'Variables used: {", ".join(VARS[x][0] for x in r["xs"])}.</span></div>', unsafe_allow_html=True)
            for f in r["flags"]:
                st.warning(f"Extrapolation: {f}. Treat this {name.lower()} figure with extra caution.")

    c1, c2 = st.columns(2, gap="large")
    c1.plotly_chart(history_chart(R["rent"], "Annual rent: history vs your scenario"), width="stretch", key=f"h1_{rk}")
    c2.plotly_chart(history_chart(R["cost"], "Construction cost: history vs your scenario", True), width="stretch", key=f"h2_{rk}")

    rows = []
    for t, v in S["res"].items():
        rows.append({"Property type": t, "Annual rent (₦)": round(v["rent"]["p"]), "Rent 95% low": round(v["rent"]["lo"]), "Rent 95% high": round(v["rent"]["hi"]),
                     "Rent past error (%)": round(v["rent"]["mape"], 1), "Cost (₦/m²)": round(v["cost"]["p"]), "Cost 95% low": round(v["cost"]["lo"]),
                     "Cost 95% high": round(v["cost"]["hi"]), "Cost past error (%)": round(v["cost"]["mape"], 1)})
    tbl = pd.DataFrame(rows)
    st.markdown('<div class="sec">All property types, same scenario</div>', unsafe_allow_html=True)
    st.dataframe(tbl, width="stretch", hide_index=True)
    st.download_button("Download results (CSV)", tbl.to_csv(index=False).encode(), f"lagos_{rk.lower()}_predictions.csv", "text/csv", key=f"dl_{rk}")


# ------------------------------------------------------------------ page
st.markdown(
    """<div class="hero"><h1>Lagos Prime-Residential Property Predictor</h1>
    <p>Scenario analysis for construction cost (₦/m²) and annual rental value (₦) in prime Lagos corridors.
    Set a macroeconomic scenario, choose which variables to include, and see each prediction with an honest measure of how reliable it is.</p></div>""",
    unsafe_allow_html=True,
)

with st.expander("How to use this tool (about 60 seconds)", expanded=True):
    s = st.columns(4, gap="medium")
    steps = [("STEP 1", "Pick a region and type", "Choose the Island or Mainland tab, then a property type."),
             ("STEP 2", "Set your scenario", "Move the sliders for inflation, exchange rate, MPR and GDP growth. Defaults are the 2026 preliminary values."),
             ("STEP 3", "Choose variables", "Tick or untick variables to test a simpler model. In the Island cost model the exchange rate is never used."),
             ("STEP 4", "Press Predict and read the rating", "Check the confidence badge and the 95% range before using any number.")]
    for col, (a, b, c) in zip(s, steps):
        col.markdown(f'<div class="step"><b>{a}</b><h4>{b}</h4><p>{c}</p></div>', unsafe_allow_html=True)
    st.markdown("**Reading the reliability badge.** It uses the model's average error when predicting years it had not seen (leave-one-year-out MAPE, Lewis 1982 bands):")
    st.markdown("| Past error | Rating | What it means |\n|---|---|---|\n| Under 10% | High confidence | Use for planning |\n| 10% to 20% | Good confidence | Use the range as a planning band |\n"
                "| 20% to 50% | Directional only | Rough guide, plan around the range |\n| Over 50% | Low reliability | Compare scenarios only |")

tabs = st.tabs(["🏝️ Island: Lekki, VI, Ikoyi", "🏘️ Mainland: Yaba, Ikeja, Surulere", "📘 Method and data"])
for tab, (rk, cfg) in zip(tabs[:2], REGIONS.items()):
    with tab:
        render_region(rk, cfg)

with tabs[2]:
    st.markdown("### How the models work")
    st.markdown(
        "Each property type has two linear regression models (ordinary least squares), one for annual rent and one for construction cost, "
        "estimated on annual data from 2016 to 2026. When you untick a variable, the app refits the model without it, so every number "
        "you see comes from the exact specification you chose. In the Island cost models the exchange rate is excluded because that cost series is backdated through it.")
    st.markdown("### Limitations you should know about")
    st.markdown("- **Small sample.** Each model rests on 11 annual points, so ranges are wide and coefficients are unstable.\n"
                "- **Regional, not corridor-level.** A prediction is an average for the region and property type.\n"
                "- **2026 is preliminary.** Macro values for 2026 were flagged for verification in the source data.\n"
                "- **Extrapolation.** Scenarios outside the 2016 to 2026 range trigger a warning, and the model is least reliable there.\n"
                "- **Scenario tool.** Outputs are conditional on your inputs and are not valuations or financial advice.")
    for rk, cfg in REGIONS.items():
        d_r, _ = load_region(cfg["file"])
        if not d_r:
            continue
        st.markdown(f"## {rk} data")
        if d_r.get("notes"):
            st.info(d_r["notes"])
        for key, title in (("cv_tbl", "Study-reported accuracy (leave-one-year-out)"), ("cagr_tbl", "Historical growth"), ("macro", "Macroeconomic data and sources")):
            if key in d_r:
                st.markdown(f"**{title}**")
                st.dataframe(d_r[key], width="stretch", hide_index=True)

st.markdown("---")
st.caption("Scenario analysis tool for academic and planning use. Island and Mainland are independent models with a shared interface.")
