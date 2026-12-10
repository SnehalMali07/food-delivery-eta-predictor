"""Food Delivery ETA Dashboard (Streamlit).

Run from the repo root:  streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (DAY_ORDER, D_LAT, D_LON, R_LAT, R_LON, TARGET, TRAFFIC,
                   VEHICLE, WEATHER, build_input_row, haversine_km, prepare_data)

ROOT = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [ROOT / "data" / "cleaned" / "featured_data.csv",
                   ROOT / "data" / "cleaned" / "Zomato_Cleaned.csv"]
MODEL_PATH = ROOT / "models" / "eta_model.pkl"
COLUMNS_PATH = ROOT / "models" / "feature_columns.json"   # list of model input columns
METRICS_PATH = ROOT / "models" / "metrics.json"           # {"Linear Regression": {"MAE":..}, ...}
PRED_PATH = ROOT / "outputs" / "test_predictions.csv"     # columns: actual, predicted, order_hour

st.set_page_config(page_title="Food Delivery ETA Dashboard", layout="wide")

TRAFFIC_ORDER = ["Low", "Medium", "High", "Jam"]
LABELS = {TARGET: "Avg delivery time (min)", WEATHER: "Weather",
          TRAFFIC: "Traffic density", VEHICLE: "Vehicle type"}


def show(fig):
    """Display a Plotly chart (works on old and new Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


@st.cache_data
def load_data():
    for path in DATA_CANDIDATES:
        if path.exists():
            return prepare_data(pd.read_csv(path))
    return None


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    columns = None
    if COLUMNS_PATH.exists():
        columns = json.loads(COLUMNS_PATH.read_text())
    elif hasattr(model, "feature_names_in_"):
        columns = list(model.feature_names_in_)
    return model, columns


df = load_data()
if df is None:
    st.error("Cleaned data not found. Put the cleaned CSV in data/cleaned/ "
             "(see DATA_CANDIDATES at the top of app.py).")
    st.stop()


def options(col, fallback):
    return sorted(df[col].dropna().unique().tolist()) if col in df.columns else fallback


# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
weather_sel = st.sidebar.multiselect("Weather", options(WEATHER, []), default=options(WEATHER, []))
traffic_sel = st.sidebar.multiselect("Traffic", options(TRAFFIC, []), default=options(TRAFFIC, []))
vehicle_sel = st.sidebar.multiselect("Vehicle", options(VEHICLE, []), default=options(VEHICLE, []))
late_limit = st.sidebar.slider("A delivery is 'late' above (min)", 20, 45, 30)

view = df[df[WEATHER].isin(weather_sel) & df[TRAFFIC].isin(traffic_sel) & df[VEHICLE].isin(vehicle_sel)]
if view.empty:
    st.warning("No rows match these filters.")
    st.stop()

st.title("Food Delivery Prep-Time & ETA Predictor")
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Peak-hour bottlenecks", "Model performance", "ETA calculator"])

# ---------------- Tab 1: Overview ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Average delivery time", f"{view[TARGET].mean():.1f} min")
    c2.metric("Average distance", f"{view['distance_km'].mean():.1f} km")
    c3.metric(f"Late deliveries (> {late_limit} min)", f"{(view[TARGET] > late_limit).mean() * 100:.1f}%")

    left, right = st.columns(2)
    for col_name, title, container in [(WEATHER, "Delivery time by weather", left),
                                       (TRAFFIC, "Delivery time by traffic density", right)]:
        data = view.groupby(col_name)[TARGET].mean().sort_values().reset_index()
        fig = px.bar(data, x=col_name, y=TARGET, text_auto=".1f", title=title, labels=LABELS)
        with container:
            show(fig)

    left, right = st.columns(2)
    data = view.groupby(VEHICLE)[TARGET].mean().sort_values().reset_index()
    with left:
        show(px.bar(data, x=VEHICLE, y=TARGET, text_auto=".1f", title="Delivery time by vehicle type",
                    labels=LABELS))
    data = view.groupby([TRAFFIC, VEHICLE])[TARGET].mean().reset_index()
    with right:
        show(px.bar(data, x=TRAFFIC, y=TARGET, color=VEHICLE, barmode="group",
                    title="Vehicle type x traffic level", labels=LABELS,
                    category_orders={TRAFFIC: TRAFFIC_ORDER}))

# ---------------- Tab 2: Bottlenecks ----------------
with tab2:
    pivot = view.pivot_table(index="order_hour", columns="day_of_week", values=TARGET, aggfunc="mean")
    # Show all 24 hours (hours with no orders stay blank) so the rows are evenly spaced
    pivot = pivot.reindex(index=range(24), columns=[d for d in DAY_ORDER if d in pivot.columns])
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale="YlOrRd",
                    labels=dict(x="Day of week", y="Hour of day", color="Avg minutes"),
                    title="Average delivery time by hour and day (darker = slower)")
    fig.update_yaxes(dtick=1)
    show(fig)

    left, right = st.columns(2)
    hourly = view.groupby("order_hour")[TARGET].mean().reindex(range(24)).rename_axis("order_hour").reset_index()
    with left:
        fig_h = px.line(hourly, x="order_hour", y=TARGET, markers=True, labels=LABELS | {"order_hour": "Order hour"},
                        title="Average delivery time by hour")
        fig_h.update_xaxes(dtick=2)
        show(fig_h)
    rush = view.groupby("is_rush_hour")[TARGET].mean().reset_index()
    rush["Period"] = rush["is_rush_hour"].map({0: "Non-rush", 1: "Rush (lunch/dinner)"})
    with right:
        show(px.bar(rush, x="Period", y=TARGET, text_auto=".1f", title="Rush hour vs other hours"))
    diff = rush.set_index("is_rush_hour")[TARGET]
    if 0 in diff.index and 1 in diff.index:
        st.info(f"Rush hours add about {diff[1] - diff[0]:.1f} minutes to the average delivery.")

# ---------------- Tab 3: Model performance ----------------
with tab3:
    if METRICS_PATH.exists():
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(json.loads(METRICS_PATH.read_text())).T.round(3))
    else:
        st.info("models/metrics.json not found yet. M3 saves MAE, RMSE and R2 there.")
    if PRED_PATH.exists():
        pred = pd.read_csv(PRED_PATH)
        fig = px.scatter(pred, x="actual", y="predicted", opacity=0.35,
                         title="Actual vs predicted delivery time (test set)")
        top = float(max(pred["actual"].max(), pred["predicted"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(dash="dash"))
        show(fig)
        if "order_hour" in pred.columns:
            pred["abs_error"] = (pred["actual"] - pred["predicted"]).abs()
            err = pred.groupby("order_hour")["abs_error"].mean().reset_index()
            show(px.bar(err, x="order_hour", y="abs_error", title="Mean absolute error by hour"))
    else:
        st.info("outputs/test_predictions.csv not found yet. M3 saves actual and predicted values there.")

# ---------------- Tab 4: ETA calculator ----------------
with tab4:
    st.subheader("ETA calculator")
    model, expected_cols = load_model()
    if model is None:
        st.info("The trained model (models/eta_model.pkl) is not available yet. "
                "The form below works, and predictions start once M3 saves the model.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Locations**")
        r_lat = st.number_input("Restaurant latitude", value=12.9716, format="%.4f")
        r_lon = st.number_input("Restaurant longitude", value=77.5946, format="%.4f")
        d_lat = st.number_input("Customer latitude", value=12.9916, format="%.4f")
        d_lon = st.number_input("Customer longitude", value=77.6146, format="%.4f")
        distance = float(haversine_km(r_lat, r_lon, d_lat, d_lon))
        st.caption(f"Straight-line distance: {distance:.2f} km")
    with c2:
        st.markdown("**Order conditions**")
        hour = st.slider("Order hour (0-23)", 0, 23, 20)
        day = st.selectbox("Day of week", DAY_ORDER)
        weather = st.selectbox("Weather", options(WEATHER, ["Sunny", "Cloudy", "Fog", "Stormy"]))
        traffic = st.selectbox("Traffic", options(TRAFFIC, ["Low", "Medium", "High", "Jam"]))
        vehicle = st.selectbox("Vehicle", options(VEHICLE, ["motorcycle", "scooter"]))
        multiple = st.selectbox("Other deliveries on the same trip", [0, 1, 2, 3])
        if "order_volume" in df.columns:
            vol_max = int(df["order_volume"].max())
            volume = st.slider("Orders in this hour (order volume)", 1, vol_max,
                               int(df["order_volume"].median()))
        else:
            volume = 100

    with st.expander("More options (defaults are typical values)"):
        order_type = st.selectbox("Order type", options("Type_of_order", ["Snack", "Meal", "Drinks", "Buffet"]))
        festival = st.selectbox("Festival", options("Festival", ["No", "Yes"]))
        city = st.selectbox("City type", options("City", ["Metropolitian", "Urban", "Semi-Urban"]))
        age = st.number_input("Delivery person age", 18, 60, 30)
        rating = st.number_input("Delivery person rating", 1.0, 5.0, 4.6, step=0.1)
        veh_cond = st.selectbox("Vehicle condition (0-3)", [0, 1, 2, 3], index=1)

    if st.button("Predict delivery time", type="primary"):
        inputs = {"distance_km": distance, "order_hour": hour, "day_of_week": day,
                  WEATHER: weather, TRAFFIC: traffic, VEHICLE: vehicle,
                  "multiple_deliveries": multiple, "order_volume": volume,
                  "Type_of_order": order_type,
                  "Festival": festival, "City": city, "Delivery_person_Age": age,
                  "Delivery_person_Ratings": rating, "Vehicle_condition": veh_cond}
        if model is None:
            st.warning("No model file yet, so there is nothing to predict with.")
        else:
            try:
                row = build_input_row(inputs, expected_cols)
                minutes = float(model.predict(row)[0])
                st.success(f"Estimated delivery time: {minutes:.0f} minutes")
            except KeyError as err:
                st.error(str(err))
