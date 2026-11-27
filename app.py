import streamlit as st
import pickle, json, os
import numpy as np
import pandas as pd

st.set_page_config(page_title="Lagos Property Predictor", page_icon="🏠", layout="wide")
st.title("Lagos Residential Property Predictor")
st.caption("Scenario analysis tool for prime Lagos residential cost and rent. Two regions, one interface.")

def load_models(region):
    try:
        with open(f'models/{region}_rent.pkl', 'rb') as f:
            rent_model = pickle.load(f)
        with open(f'models/{region}_cost.pkl', 'rb') as f:
            cost_model = pickle.load(f)
        with open(f'models/{region}_metadata.json', 'r') as f:
            meta = json.load(f)
        return rent_model, cost_model, meta
    except FileNotFoundError:
        return None, None, None

def render_calculator(region_label, corridors, meta, rent_model, cost_model):
    if rent_model is None:
        st.warning(f"The {region_label} model is not yet integrated. "
                   f"This tab will activate once the {region_label} analysis "
                   f"is complete and the model files are uploaded.")
        return

    st.subheader(f"{region_label} Calculator")
    st.caption(f"Corridors: {', '.join(corridors)} | "
               f"Training: {meta['training_years']} | "
               f"Holdout MAPE: rent {meta['mape_rent_2026_pct']}%, cost {meta['mape_cost_2026_pct']}%")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Macroeconomic inputs**")
        inf  = st.number_input("Inflation (%)", value=22.0, step=0.5, key=f'{region_label}_inf')
        exch = st.number_input("Exchange rate (₦/$)", value=1580.0, step=10.0, key=f'{region_label}_exch')
        mpr  = st.number_input("MPR (%)", value=26.5, step=0.25, key=f'{region_label}_mpr')
        gdp  = st.number_input("Real GDP growth (%)", value=4.0, step=0.1, key=f'{region_label}_gdp')
        emp  = st.number_input("Employment rate (%)", value=80.0, step=0.5, key=f'{region_label}_emp')

    with col2:
        st.markdown("**Property specification**")
        corridor = st.selectbox("Corridor", corridors, key=f'{region_label}_corridor')
        ptype = st.selectbox("Property type", list(meta['typology_multipliers'].keys()), key=f'{region_label}_ptype')

    # Build input row in the predictor order
    inputs = pd.DataFrame([{
        'inflation_annual_avg_pct': inf,
        'exchange_rate_ngn_usd_annual_avg': exch,
        'mpr_year_end_pct': mpr,
        'real_gdp_growth_pct': gdp,
        'employment_rate_pct': emp
    }])
    pred_rent = float(rent_model.predict(inputs).iloc[0])
    pred_cost = float(cost_model.predict(inputs).iloc[0])

    # Apply typology multiplier
    mult = meta['typology_multipliers'][ptype]
    typology_rent = pred_rent * mult
    typology_cost = pred_cost * mult

    st.markdown("---")
    st.markdown(f"**Predicted values for {ptype} in {corridor}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Annual Rent", f"₦{typology_rent:,.0f}")
    c2.metric("Cost per m²", f"₦{typology_cost:,.0f}")
    c3.metric("Model MAPE (rent)", f"{meta['mape_rent_2026_pct']}%")

    st.caption(
        f"Corridor mean prediction: rent ₦{pred_rent:,.0f}/year, cost ₦{pred_cost:,.0f}/m². "
        f"Typology multiplier of {mult} applied for {ptype}. "
        f"Multiplier derived from the base model's typology hierarchy."
    )

    with st.expander("About this model"):
        st.write(f"**Training years:** {meta['training_years']}")
        st.write(f"**Holdout year:** {meta['holdout_year']}")
        st.write(f"**Rent MAPE (holdout):** {meta['mape_rent_2026_pct']}%")
        st.write(f"**Cost MAPE (holdout):** {meta['mape_cost_2026_pct']}%")
        st.write(f"**Rent MAPE (LOYO):** {meta['mape_rent_loyo_pct']}%")
        st.write(f"**Cost MAPE (LOYO):** {meta['mape_cost_loyo_pct']}%")
        st.write(f"**Data sources:** {', '.join(meta['data_sources'])}")
        st.write("**Note:** Predictions are directional scenario estimates. "
                 "Holdout MAPE above 20% indicates the model is useful for directional "
                 "planning but not standalone forecasting.")

# Load both regions
island_rent, island_cost, island_meta = load_models('island')
mainland_rent, mainland_cost, mainland_meta = load_models('mainland')

# Two tabs
tab_island, tab_mainland = st.tabs([
    "🏝️ Island — Lekki, VI, Ikoyi",
    "🏘️ Mainland — Yaba, Ikeja, Surulere"
])

with tab_island:
    corridors = island_meta['corridors'] if island_meta else ['Lekki Phase 1', 'Victoria Island', 'Ikoyi']
    render_calculator('Island', corridors, island_meta, island_rent, island_cost)

with tab_mainland:
    corridors = mainland_meta['corridors'] if mainland_meta else ['Yaba', 'Ikeja', 'Surulere']
    render_calculator('Mainland', corridors, mainland_meta, mainland_rent, mainland_cost)

st.markdown("---")
st.caption(
    "Two independent models, one shared interface. Island model estimated on Lekki Phase 1, "
    "Victoria Island, and Ikoyi. Mainland model estimated on Yaba, Ikeja, and Surulere. "
    "Each model uses the same five macroeconomic predictors and produces regional predictions "
    "that can be compared side by side."
)