import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Home CO₂ Predictor", page_icon="🏠", layout="wide")

bundle = joblib.load("epc_model.joblib")
model, COLS, DEFAULTS = bundle["model"], bundle["columns"], bundle["defaults"]

RATINGS = {"Very poor": 1, "Poor": 2, "Average": 3, "Good": 4, "Very good": 5}
REGIONS = {
    "E12000001": "North East", "E12000002": "North West", "E12000003": "Yorkshire and The Humber",
    "E12000004": "East Midlands", "E12000005": "West Midlands", "E12000006": "East of England",
    "E12000007": "London", "E12000008": "South East", "E12000009": "South West",
}


def dummy_options(prefix, base):
    """Categories the model knows for a one-hot column group (base = the dropped first category)."""
    return [base] + sorted(c[len(prefix):] for c in COLS if c.startswith(prefix))


def set_dummy(row, prefix, value):
    for c in COLS:
        if c.startswith(prefix):
            row[c] = 0
    if prefix + value in row.index:
        row[prefix + value] = 1


def predict(row):
    return float(np.expm1(model.predict(row[COLS].to_frame().T.astype(float))[0]))


# ---------------- inputs ----------------
st.title("🏠 Home CO₂ Emissions Predictor")
st.caption("Gradient Boosting model trained on ~160k English EPC certificates (2025). "
           "Test R² 0.91, MAE 0.33 t/yr. Validated on 2026 certificates (R² 0.91).")

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("The home")
    ptype = st.selectbox("Property type", dummy_options("property_type_", "Bungalow"), index=2)
    form = st.selectbox("Built form", dummy_options("built_form_", "Detached"))
    area = st.slider("Floor area (m²)", 20, 400, 90)
    rooms = st.slider("Habitable rooms", 1, 10, 4)
    year = st.slider("Year built", 1850, 2026, 1965)
    region_code = st.selectbox("Region", dummy_options("region_", "E12000001"),
                               format_func=lambda c: REGIONS.get(c, c))
with c2:
    st.subheader("Fabric")
    walls = st.select_slider("Wall efficiency", list(RATINGS), value="Average")
    wall_ins = st.checkbox("Walls insulated", value=False)
    cavity = st.checkbox("Cavity walls", value=True)
    pitched = st.checkbox("Pitched roof", value=True)
    loft = st.slider("Loft insulation (mm)", 0, 400, 100, step=25)
    glaze = st.slider("Double/triple glazed (%)", 0, 100, 100, step=10)
with c3:
    st.subheader("Heating")
    fuel = st.selectbox("Main fuel", ["gas", "electricity", "oil", "lpg", "solid"])
    system = st.selectbox("Heating system", ["Boiler", "Heat pump", "Storage heaters", "Room heaters"])
    heat_eff = st.select_slider("Heating efficiency", list(RATINGS), value="Good")
    hw_eff = st.select_slider("Hot water efficiency", list(RATINGS), value="Good")


def roof_rating(mm):
    return 1 if mm == 0 else 2 if mm < 100 else 3 if mm < 200 else 4 if mm < 270 else 5


def glaze_rating(p):
    return 1 if p < 25 else 2 if p < 50 else 3 if p < 80 else 4


# ---------------- build feature row ----------------
row = DEFAULTS.copy()
row["total_floor_area"] = area
row["number_habitable_rooms"] = rooms
row["number_heated_rooms"] = rooms
row["build_year"] = year
row["walls_energy_eff"] = RATINGS[walls]
row["wall_insulated"] = int(wall_ins)
row["wall_cavity"] = int(cavity)
row["wall_solid"] = int(not cavity)
row["roof_pitched"] = int(pitched)
row["roof_flat"] = int(not pitched)
row["roof_ins_mm"] = loft
row["roof_energy_eff"] = roof_rating(loft)
row["multi_glaze_proportion"] = glaze
row["single_glazed"] = int(glaze < 50)
row["windows_energy_eff"] = glaze_rating(glaze)
row["mainheat_energy_eff"] = RATINGS[heat_eff]
row["hot_water_energy_eff"] = RATINGS[hw_eff]
row["mains_gas_flag"] = int(fuel == "gas")
for k, v in {"heat_boiler": "Boiler", "heat_pump": "Heat pump",
             "heat_storage": "Storage heaters", "heat_room": "Room heaters"}.items():
    row[k] = int(system == v)
row["new_format"] = 0
row["rdsap_missing"] = 0
set_dummy(row, "property_type_", ptype)
set_dummy(row, "built_form_", form)
set_dummy(row, "region_", region_code)
set_dummy(row, "fuel_group_", fuel)  # electricity is the base category

co2 = predict(row)

# ---------------- output ----------------
st.divider()
m1, m2 = st.columns([1, 2])
with m1:
    avg = 2.4
    st.metric("Predicted CO₂", f"{co2:.2f} t/yr", f"{co2 - avg:+.2f} vs median home ({avg} t)",
              delta_color="inverse")


def upgraded(base, **changes):
    r = base.copy()
    for k, v in changes.items():
        if k.endswith("_energy_eff") or k in ("roof_ins_mm", "multi_glaze_proportion"):
            r[k] = max(r[k], v)
        else:
            r[k] = v
    return r


upgrades = {
    "Insulate walls": dict(wall_insulated=1, walls_energy_eff=4),
    "Loft insulation 270mm": dict(roof_ins_mm=270, roof_energy_eff=5),
    "Full double glazing": dict(single_glazed=0, multi_glaze_proportion=100, windows_energy_eff=4),
    "Heat pump": dict(heat_pump=1, heat_boiler=0, heat_storage=0, heat_room=0,
                      mainheat_energy_eff=4, **{c: 0 for c in COLS if c.startswith("fuel_group_")}),
}
upgrades["All of the above"] = {k: v for u in upgrades.values() for k, v in u.items()}

res = []
for name, chg in upgrades.items():
    new = predict(upgraded(row, **chg))
    saving = co2 - new
    res.append({"Upgrade": name, "New CO₂ (t/yr)": round(new, 2),
                "Saving (t/yr)": round(max(saving, 0), 2),
                "Saving %": round(max(saving, 0) / co2 * 100, 1),
                "Note": "Already done / no gain" if saving < 0.02 else ""})
res = pd.DataFrame(res).sort_values("Saving (t/yr)", ascending=False)

with m2:
    import altair as alt
    st.subheader("What would retrofitting save?")
    chart = (alt.Chart(res[res["Note"] == ""])
             .mark_bar(color="#2a9d8f")
             .encode(x=alt.X("Saving (t/yr):Q", title="CO₂ saved (t/yr)"),
                     y=alt.Y("Upgrade:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250)),
                     tooltip=["Upgrade", "Saving (t/yr)", "Saving %"])
             .properties(height=220))
    st.altair_chart(chart, use_container_width=True)
st.dataframe(res.set_index("Upgrade"), use_container_width=True)

st.caption("⚠️ Estimates based on patterns in EPC data (correlation, not causation). "
           "Least reliable for solid-fuel and electrically heated homes. "
           "Use to prioritise surveys, not as a replacement for a professional retrofit assessment.")