import os
from datetime import datetime

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="APL Logistics - Supply Chain Risk Intelligence",
    page_icon="🚚",
    layout="wide",
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "APL_Logistics.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "categorical_encoders.pkl")
FEATURE_IMPORTANCE_PATH = os.path.join(BASE_DIR, "outputs", "reports", "feature_importance.csv")
MODEL_COMPARISON_PATH = os.path.join(BASE_DIR, "outputs", "reports", "model_comparison.csv")
CV_RESULTS_PATH = os.path.join(BASE_DIR, "outputs", "reports", "cross_validation_results.csv")


def get_risk_level(probability):
    if probability is None:
        return "UNKNOWN"
    if probability >= 0.70:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"


def get_risk_label_text(probability):
    risk_level = get_risk_level(probability)
    if risk_level == "HIGH":
        return "High risk"
    if risk_level == "MEDIUM":
        return "Medium risk"
    return "Low risk"


@st.cache_resource
def load_model_resources():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoders = joblib.load(ENCODER_PATH)
        return model, scaler, encoders
    except Exception as error:
        return None, None, {}


@st.cache_data
def load_dataset():
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    try:
        return pd.read_csv(DATA_PATH)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_feature_importance():
    if not os.path.exists(FEATURE_IMPORTANCE_PATH):
        return pd.DataFrame()
    try:
        return pd.read_csv(FEATURE_IMPORTANCE_PATH)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_model_evaluation_data():
    comparison_df = pd.DataFrame()
    cv_df = pd.DataFrame()

    if os.path.exists(MODEL_COMPARISON_PATH):
        comparison_df = pd.read_csv(MODEL_COMPARISON_PATH)
    if os.path.exists(CV_RESULTS_PATH):
        cv_df = pd.read_csv(CV_RESULTS_PATH)

    return comparison_df, cv_df


MODEL, SCALER, ENCODERS = load_model_resources()
FEATURE_NAMES = list(SCALER.feature_names_in_) if SCALER is not None else []


DISPLAY_FIXES = {
    "Afganistï¿½n": "Afganistán",
    "Arabia Saudï¿½": "Arabia Saudí",
    "Azerbaiyï¿½n": "Azerbaiyán",
    "Bangladï¿½s": "Bangladés",
    "Barï¿½in": "Baréin",
    "Benï¿½n": "Benín",
    "Butï¿½n": "Bután",
    "Bï¿½lgica": "Bélgica",
    "Camerï¿½n": "Camerún",
    "Emiratos ï¿½rabes Unidos": "Emiratos Árabes Unidos",
    "Espaï¿½a": "España",
    "Etiopï¿½a": "Etiopía",
    "Haitï¿½": "Haití",
    "Hungrï¿½a": "Hungría",
    "Irï¿½n": "Irán",
    "Japï¿½n": "Japón",
    "Kazajistï¿½n": "Kazajistán",
    "Kirguistï¿½n": "Kirguistán",
    "Lï¿½bano": "Líbano",
    "Mï¿½xico": "México",
    "Nï¿½ger": "Níger",
    "Omï¿½n": "Omán",
    "Pakistï¿½n": "Pakistán",
    "Papï¿½a Nueva Guinea": "Papúa Nueva Guinea",
    "Paï¿½ses Bajos": "Países Bajos",
    "Perï¿½": "Perú",
    "Repï¿½blica Centroafricana": "República Centroafricana",
    "Repï¿½blica Checa": "República Checa",
    "Repï¿½blica Democrï¿½tica del Congo": "República Democrática del Congo",
    "Repï¿½blica Dominicana": "República Dominicana",
    "Repï¿½blica de Gambia": "República de Gambia",
    "Repï¿½blica del Congo": "República del Congo",
    "Sï¿½hara Occidental": "Sáhara Occidental",
    "Sudï¿½n": "Sudán",
    "Sudï¿½n del Sur": "Sudán del Sur",
    "Taiwï¿½n": "Taiwán",
    "Tayikistï¿½n": "Tayikistán",
    "Tï¿½nez": "Túnez",
    "Turkmenistï¿½n": "Turkmenistán",
    "Turquï¿½a": "Turquía",
    "Uzbekistï¿½n": "Uzbekistán",
    "Yibuti": "Yibuti",
}


def display_value(raw_value):
    return DISPLAY_FIXES.get(raw_value, raw_value)


def get_options(column):
    encoder = ENCODERS.get(column, {})
    if not isinstance(encoder, dict):
        return []
    options = [
        {"raw": raw_value, "display": display_value(raw_value)}
        for raw_value in encoder.keys()
    ]
    options.sort(key=lambda item: str(item["display"]).lower())
    return options


def encode_display_value(column, selected_display):
    encoder = ENCODERS.get(column, {})
    if not isinstance(encoder, dict):
        return selected_display
    for raw_value, encoded_value in encoder.items():
        if display_value(raw_value) == selected_display:
            return encoded_value
    raise ValueError(f"Could not encode '{selected_display}' for feature '{column}'.")


def clean_selectbox(label, column):
    options = get_options(column)
    if not options:
        return 0
    display_options = [item["display"] for item in options]
    selected = st.selectbox(label, display_options, index=0)
    return encode_display_value(column, selected)


@st.cache_data
def prepare_analytics_dataset():
    raw_df = load_dataset()
    if raw_df.empty:
        return pd.DataFrame()

    model_df = raw_df.copy()
    model_df = model_df.drop(columns=[
        "Customer Fname",
        "Customer Lname",
        "Customer Street",
        "Customer Zipcode",
        "Customer Id",
        "Order Customer Id",
        "Days for shipping (real)",
        "Delivery Status",
        "Order Status",
    ], errors="ignore")

    for column, encoder in ENCODERS.items():
        if column not in model_df.columns:
            continue
        model_df[column] = model_df[column].fillna("Unknown").astype(str)
        model_df[column] = model_df[column].map(encoder).fillna(0)

    for feature in FEATURE_NAMES:
        if feature not in model_df.columns:
            model_df[feature] = 0

    processed = model_df[FEATURE_NAMES].copy()
    processed = processed.apply(pd.to_numeric, errors="coerce")
    processed = processed.fillna(processed.median(numeric_only=True))

    if MODEL is not None and SCALER is not None:
        scaled = SCALER.transform(processed)
        probabilities = MODEL.predict_proba(scaled)[:, 1]
        model_df["model_probability"] = probabilities
        model_df["risk_level"] = [get_risk_level(p) for p in probabilities]
        model_df["predicted_status"] = ["LATE DELIVERY" if p >= 0.5 else "ON-TIME DELIVERY" for p in probabilities]
    else:
        model_df["model_probability"] = 0.0
        model_df["risk_level"] = "UNKNOWN"
        model_df["predicted_status"] = "UNKNOWN"

    model_df["Late_delivery_risk"] = raw_df.get("Late_delivery_risk", 0)
    return model_df


def get_recommendation(risk_level):
    if risk_level == "HIGH":
        return (
            "Immediate operational attention recommended.",
            [
                "Review shipping mode and carrier commitments.",
                "Consider expedited transportation for priority orders.",
                "Monitor destination route and regional constraints.",
                "Prioritize handling and customer communication.",
                "Investigate local delivery delays before dispatch.",
            ],
        )
    if risk_level == "MEDIUM":
        return (
            "Moderate risk detected.",
            [
                "Monitor shipment progress closely.",
                "Review scheduled shipment duration and route timing.",
                "Track destination conditions and seasonal volatility.",
                "Prepare contingency logistics options when needed.",
            ],
        )
    return (
        "Low delivery risk detected.",
        [
            "Continue standard monitoring.",
            "Maintain the current dispatch and tracking process.",
        ],
    )


def render_kpi_cards(dataframe):
    total_orders = len(dataframe)
    late_deliveries = int((dataframe["Late_delivery_risk"] == 1).sum())
    on_time_deliveries = total_orders - late_deliveries
    late_rate = (late_deliveries / total_orders * 100) if total_orders else 0
    high_risk = int(dataframe.get("risk_level", pd.Series(["UNKNOWN"] * len(dataframe))).eq("HIGH").sum()) if not dataframe.empty else 0
    avg_risk = float(dataframe["model_probability"].mean() * 100) if not dataframe.empty else 0

    kpis = [
        ("Total Orders", total_orders, "Orders in dataset"),
        ("Late Deliveries", late_deliveries, "High-risk order count"),
        ("On-Time Deliveries", on_time_deliveries, "Successful deliveries"),
        ("Late Delivery Rate", f"{late_rate:.2f}%", "Share of delayed orders"),
        ("High-Risk Predictions", high_risk, "Model risk score >= 70%"),
        ("Average Late Risk Probability", f"{avg_risk:.2f}%", "Mean prediction probability"),
    ]

    cols = st.columns(3)
    for idx, (label, value, desc) in enumerate(kpis):
        with cols[idx % 3]:
            st.metric(label=label, value=value, delta=desc)


def render_executive_dashboard():
    st.title("Executive Dashboard")
    st.caption("Operational overview for late-delivery risk monitoring")

    raw_df = load_dataset()
    analytics_df = prepare_analytics_dataset()

    if raw_df.empty:
        st.warning("The dataset is not available in the expected location.")
        return

    render_kpi_cards(analytics_df if not analytics_df.empty else raw_df)

    st.subheader("Delivery Status Distribution")
    status_counts = raw_df["Late_delivery_risk"].value_counts().reindex([0, 1], fill_value=0)
    status_labels = {0: "On-Time Delivery", 1: "Late Delivery"}
    pie_df = pd.DataFrame({
        "Delivery Status": [status_labels.get(k, k) for k in status_counts.index],
        "Count": status_counts.values.astype(int),
    })
    fig = px.pie(pie_df, values="Count", names="Delivery Status", hole=0.45, color_discrete_sequence=["#2E8B57", "#D95F02"])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Late Delivery by Market")
        market_df = raw_df.groupby("Market", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
        market_df["Late Delivery Rate"] = market_df["Late Delivery Rate"] * 100
        fig_market = px.bar(market_df.sort_values("Late Delivery Rate", ascending=False), x="Market", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="RdYlGn_r")
        fig_market.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-30)
        st.plotly_chart(fig_market, use_container_width=True)

    with c2:
        st.subheader("Late Delivery by Shipping Mode")
        mode_df = raw_df.groupby("Shipping Mode", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
        mode_df["Late Delivery Rate"] = mode_df["Late Delivery Rate"] * 100
        fig_mode = px.bar(mode_df.sort_values("Late Delivery Rate", ascending=False), x="Shipping Mode", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="YlOrRd")
        fig_mode.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-25)
        st.plotly_chart(fig_mode, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Late Delivery by Customer Segment")
        segment_df = raw_df.groupby("Customer Segment", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
        segment_df["Late Delivery Rate"] = segment_df["Late Delivery Rate"] * 100
        fig_segment = px.bar(segment_df.sort_values("Late Delivery Rate", ascending=False), x="Customer Segment", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="Plasma")
        fig_segment.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_segment, use_container_width=True)

    with c2:
        st.subheader("Regional Risk Analysis")
        region_df = raw_df.groupby("Order Region", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
        region_df["Late Delivery Rate"] = region_df["Late Delivery Rate"] * 100
        fig_region = px.bar(region_df.sort_values("Late Delivery Rate", ascending=False), x="Order Region", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="Blues")
        fig_region.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-25)
        st.plotly_chart(fig_region, use_container_width=True)

    st.subheader("Scheduled Shipment Days vs Late Delivery")
    scheduled_df = raw_df.groupby("Days for shipment (scheduled)", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
    scheduled_df["Late Delivery Rate"] = scheduled_df["Late Delivery Rate"] * 100
    fig_days = px.line(scheduled_df, x="Days for shipment (scheduled)", y="Late Delivery Rate", markers=True)
    fig_days.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Days for shipment (scheduled)", yaxis_title="Late delivery rate (%)")
    st.plotly_chart(fig_days, use_container_width=True)

    st.subheader("Key Operational Insights")
    market_risk = raw_df.groupby("Market")["Late_delivery_risk"].mean().idxmax()
    shipping_risk = raw_df.groupby("Shipping Mode")["Late_delivery_risk"].mean().idxmax()
    segment_risk = raw_df.groupby("Customer Segment")["Late_delivery_risk"].mean().idxmax()
    region_risk = raw_df.groupby("Order Region")["Late_delivery_risk"].mean().idxmax()
    feature_importance = load_feature_importance()
    top_feature = feature_importance.iloc[0]["Feature"] if not feature_importance.empty else "Shipping Mode"

    insights = [
        f"1. The highest-risk market is {market_risk}, indicating elevated delivery risk compared with other operating regions.",
        f"2. {shipping_risk} is the strongest shipping-risk mode in the historical data, which aligns with operational exposure patterns.",
        f"3. {segment_risk} customers show the highest observed late-delivery risk profile in the current dataset.",
        f"4. {region_risk} is the highest-risk operational region based on regional late-delivery rate analysis.",
        f"5. {top_feature} is the most influential feature in the trained model’s decision logic and should be prioritized in monitoring workflows.",
    ]
    for insight in insights:
        st.markdown(f"- {insight}")


def render_prediction_page():
    st.title("Risk Prediction")
    st.caption("Enter shipment details to estimate late-delivery risk using the trained model artifact.")

    model, scaler, encoders = load_model_resources()
    if model is None or scaler is None:
        st.error("The trained model, scaler, or encoder files are missing. Please restore the project artifacts before using prediction.")
        return

    with st.form("risk_form"):
        st.subheader("Order Information")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            type_value = clean_selectbox("Type", "Type")
        with c2:
            shipping_mode = clean_selectbox("Shipping Mode", "Shipping Mode")
        with c3:
            market = clean_selectbox("Market", "Market")
        with c4:
            customer_segment = clean_selectbox("Customer Segment", "Customer Segment")

        st.subheader("Shipping Information")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            scheduled_days = st.number_input("Days for shipment (scheduled)", min_value=0, max_value=30, value=4)
        with c2:
            order_country = clean_selectbox("Order Country", "Order Country")
        with c3:
            order_state = clean_selectbox("Order State", "Order State")
        with c4:
            order_city = clean_selectbox("Order City", "Order City")

        c1, c2, c3 = st.columns(3)
        with c1:
            order_region = clean_selectbox("Order Region", "Order Region")
        with c2:
            customer_country = clean_selectbox("Customer Country", "Customer Country")
        with c3:
            customer_state = clean_selectbox("Customer State", "Customer State")

        c1, c2, c3 = st.columns(3)
        with c1:
            customer_city = clean_selectbox("Customer City", "Customer City")
        with c2:
            department_id = st.number_input("Department Id", min_value=0, value=1)
        with c3:
            department_name = clean_selectbox("Department Name", "Department Name")

        st.subheader("Product Information")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            category_id = st.number_input("Category Id", min_value=0, value=1)
        with c2:
            category_name = clean_selectbox("Category Name", "Category Name")
        with c3:
            product_name = clean_selectbox("Product Name", "Product Name")
        with c4:
            product_price = st.number_input("Product Price", min_value=0.0, value=100.0, step=10.0)

        st.subheader("Order Financial Information")
        c1, c2, c3 = st.columns(3)
        with c1:
            sales = st.number_input("Sales", min_value=0.0, value=100.0, step=10.0)
        with c2:
            sales_per_customer = st.number_input("Sales per customer", min_value=0.0, value=200.0, step=10.0)
        with c3:
            benefit_per_order = st.number_input("Benefit per order", min_value=0.0, value=50.0, step=10.0)

        c1, c2, c3 = st.columns(3)
        with c1:
            order_item_discount = st.number_input("Order Item Discount", min_value=0.0, value=10.0, step=1.0)
        with c2:
            order_item_discount_rate = st.number_input("Order Item Discount Rate", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
        with c3:
            order_item_product_price = st.number_input("Order Item Product Price", min_value=0.0, value=100.0, step=10.0)

        c1, c2, c3 = st.columns(3)
        with c1:
            order_item_profit_ratio = st.number_input("Order Item Profit Ratio", value=0.20, step=0.01)
        with c2:
            order_item_quantity = st.number_input("Order Item Quantity", min_value=1, value=1)
        with c3:
            order_item_total = st.number_input("Order Item Total", min_value=0.0, value=90.0, step=10.0)

        c1, c2, c3 = st.columns(3)
        with c1:
            order_profit_per_order = st.number_input("Order Profit Per Order", min_value=0.0, value=20.0, step=10.0)
        with c2:
            latitude = st.number_input("Latitude", value=10.0, format="%.6f")
        with c3:
            longitude = st.number_input("Longitude", value=78.0, format="%.6f")

        submitted = st.form_submit_button("PREDICT DELIVERY RISK", use_container_width=True)

    if submitted:
        input_data = {
            "Type": type_value,
            "Days for shipment (scheduled)": scheduled_days,
            "Benefit per order": benefit_per_order,
            "Sales per customer": sales_per_customer,
            "Category Id": category_id,
            "Category Name": category_name,
            "Customer City": customer_city,
            "Customer Country": customer_country,
            "Customer Segment": customer_segment,
            "Customer State": customer_state,
            "Department Id": department_id,
            "Department Name": department_name,
            "Latitude": latitude,
            "Longitude": longitude,
            "Market": market,
            "Order City": order_city,
            "Order Country": order_country,
            "Order Item Discount": order_item_discount,
            "Order Item Discount Rate": order_item_discount_rate,
            "Order Item Product Price": order_item_product_price,
            "Order Item Profit Ratio": order_item_profit_ratio,
            "Order Item Quantity": order_item_quantity,
            "Sales": sales,
            "Order Item Total": order_item_total,
            "Order Profit Per Order": order_profit_per_order,
            "Order Region": order_region,
            "Order State": order_state,
            "Product Name": product_name,
            "Product Price": product_price,
            "Shipping Mode": shipping_mode,
        }

        try:
            input_df = pd.DataFrame([input_data])
            input_df = input_df[FEATURE_NAMES]
            input_df = input_df.apply(pd.to_numeric, errors="raise")
            scaled = scaler.transform(input_df)
            prediction = model.predict(scaled)[0]
            probability = model.predict_proba(scaled)[0][1] if hasattr(model, "predict_proba") else None
            risk_level = get_risk_level(probability)
            delivery_status = "LATE DELIVERY" if prediction == 1 else "ON-TIME DELIVERY"

            if "prediction_history" not in st.session_state:
                st.session_state.prediction_history = []

            st.session_state.prediction_history.append({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Shipping Mode": shipping_mode,
                "Market": market,
                "Customer Segment": customer_segment,
                "Order Country": order_country,
                "Product Name": product_name,
                "Predicted Status": delivery_status,
                "Probability": float(probability) if probability is not None else 0.0,
                "Risk Level": risk_level,
                "Prediction Class": int(prediction),
            })

            st.divider()
            st.subheader("Delivery Risk Assessment")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Prediction", delivery_status)
            with c2:
                st.metric("Risk Level", risk_level)
            with c3:
                st.metric("Late Probability", f"{(probability * 100):.2f}%" if probability is not None else "N/A")

            if risk_level == "HIGH":
                st.error("High risk: the order is likely to experience a late delivery.")
            elif risk_level == "MEDIUM":
                st.warning("Medium risk: the shipment should be monitored closely.")
            else:
                st.success("Low risk: the shipment is within expected delivery tolerance.")

            if probability is not None:
                st.progress(float(probability))

            st.subheader("Recommended Action")
            title, actions = get_recommendation(risk_level)
            st.markdown(f"**{title}**")
            for action in actions:
                st.markdown(f"- {action}")

        except Exception as error:
            st.error(f"Prediction failed: {error}")


def render_risk_analytics():
    st.title("Risk Analytics")
    raw_df = load_dataset()
    if raw_df.empty:
        st.warning("Dataset is unavailable.")
        return

    st.subheader("Risk by Market")
    market_df = raw_df.groupby("Market", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
    market_df["Late Delivery Rate"] = market_df["Late Delivery Rate"] * 100
    fig = px.bar(market_df.sort_values("Late Delivery Rate", ascending=False), x="Market", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Risk by Shipping Mode")
    mode_df = raw_df.groupby("Shipping Mode", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
    mode_df["Late Delivery Rate"] = mode_df["Late Delivery Rate"] * 100
    fig = px.bar(mode_df.sort_values("Late Delivery Rate", ascending=False), x="Shipping Mode", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="YlOrRd")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Risk by Customer Segment")
    segment_df = raw_df.groupby("Customer Segment", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
    segment_df["Late Delivery Rate"] = segment_df["Late Delivery Rate"] * 100
    fig = px.bar(segment_df.sort_values("Late Delivery Rate", ascending=False), x="Customer Segment", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="Plasma")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Risk by Region")
    region_df = raw_df.groupby("Order Region", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
    region_df["Late Delivery Rate"] = region_df["Late Delivery Rate"] * 100
    fig = px.bar(region_df.sort_values("Late Delivery Rate", ascending=False), x="Order Region", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="Blues")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Countries with Highest Late-Delivery Rate")
    country_df = raw_df.groupby("Order Country", as_index=False)["Late_delivery_risk"].mean().rename(columns={"Late_delivery_risk": "Late Delivery Rate"})
    country_df["Late Delivery Rate"] = country_df["Late Delivery Rate"] * 100
    fig = px.bar(country_df.sort_values("Late Delivery Rate", ascending=False).head(15), x="Order Country", y="Late Delivery Rate", color="Late Delivery Rate", color_continuous_scale="Viridis")
    fig.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(fig, use_container_width=True)


def render_feature_importance():
    st.title("Feature Importance")
    importance_df = load_feature_importance()
    if importance_df.empty:
        st.warning("Feature importance file is unavailable.")
        return

    if "Feature" not in importance_df.columns or "Importance" not in importance_df.columns:
        st.warning("The feature importance artifact does not contain the expected columns.")
        return

    st.caption("Feature importance indicates the relative contribution of each feature to the Decision Tree's predictive decisions. It should be interpreted as model-level importance rather than causal evidence.")
    top_selector = st.selectbox("Select feature count", ["Top 5", "Top 10", "Top 15", "Top 20", "All Features"])

    if top_selector == "Top 5":
        n = 5
    elif top_selector == "Top 10":
        n = 10
    elif top_selector == "Top 15":
        n = 15
    elif top_selector == "Top 20":
        n = 20
    else:
        n = None

    filtered = importance_df.sort_values("Importance", ascending=False)
    if n is not None:
        filtered = filtered.head(n)

    fig = px.bar(filtered, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="Tealgrn")
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"), xaxis_title="Importance Score")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(filtered, use_container_width=True)


def render_prediction_history():
    st.title("Prediction History")
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    history = pd.DataFrame(st.session_state.prediction_history)
    if history.empty:
        st.info("No predictions have been recorded yet.")
        return

    history["Probability"] = history["Probability"].round(4)
    st.metric("Total predictions", len(history))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("High-risk predictions", int((history["Risk Level"] == "HIGH").sum()))
    with c2:
        st.metric("Medium-risk predictions", int((history["Risk Level"] == "MEDIUM").sum()))
    with c3:
        st.metric("Low-risk predictions", int((history["Risk Level"] == "LOW").sum()))
    with c4:
        st.metric("Predicted late deliveries", int((history["Predicted Status"] == "LATE DELIVERY").sum()))

    csv = history.to_csv(index=False)
    st.download_button("Download Prediction History CSV", data=csv, file_name="prediction_history.csv", mime="text/csv")
    st.dataframe(history, use_container_width=True)


def render_data_explorer():
    st.title("Data Explorer")
    raw_df = load_dataset()
    if raw_df.empty:
        st.warning("The raw dataset is unavailable.")
        return

    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Rows", raw_df.shape[0])
    with c2:
        st.metric("Columns", raw_df.shape[1])
    with c3:
        st.metric("Missing values", int(raw_df.isnull().sum().sum()))
    with c4:
        st.metric("Duplicate records", int(raw_df.duplicated().sum()))

    st.subheader("Filter Data")
    filters = {}
    filter_cols = ["Market", "Shipping Mode", "Customer Segment", "Order Region", "Order Country"]
    for col in filter_cols:
        if col in raw_df.columns:
            values = ["All"] + sorted(raw_df[col].dropna().astype(str).unique().tolist())
            selected = st.selectbox(f"{col}", values, index=0)
            if selected != "All":
                filters[col] = selected

    delivery_filter = st.selectbox("Delivery Status", ["All", "Late Delivery", "On-Time Delivery"])
    if delivery_filter != "All":
        filters["Delivery Status"] = delivery_filter

    filtered_df = raw_df.copy()
    for col, value in filters.items():
        if col == "Delivery Status":
            mapped_status = 1 if value == "Late Delivery" else 0
            filtered_df = filtered_df[filtered_df["Late_delivery_risk"] == mapped_status]
        else:
            filtered_df = filtered_df[filtered_df[col].astype(str) == value]

    st.dataframe(filtered_df.head(200), use_container_width=True)


def render_model_performance():
    st.title("Model Performance")
    comparison_df, cv_df = load_model_evaluation_data()

    if comparison_df.empty:
        st.warning("Model comparison file not found.")
        return

    st.caption("Model evaluation metrics are based on the saved project artifacts, not on newly retrained models.")
    st.subheader("Model Comparison")
    comparison_df = comparison_df.rename(columns={
        "Unnamed: 0": "Model",
        "Accuracy": "Accuracy",
        "Precision": "Precision",
        "Recall": "Recall",
        "F1 Score": "F1 Score",
        "ROC AUC": "ROC AUC",
    })
    if "Model" not in comparison_df.columns and comparison_df.columns.size > 0:
        comparison_df.insert(0, "Model", comparison_df.columns[0])
        comparison_df = comparison_df.rename(columns={comparison_df.columns[0]: "Model"})

    if "Model" in comparison_df.columns:
        st.dataframe(comparison_df, use_container_width=True)

    st.subheader("Cross-Validation Results")
    if not cv_df.empty:
        st.dataframe(cv_df, use_container_width=True)

    st.subheader("Selected Final Model")
    st.markdown("**Model Type**: Decision Tree Classifier")
    st.markdown("**Task**: Binary Classification")
    st.markdown("**Target**: Late Delivery Risk")

    selected_metrics = comparison_df[comparison_df.iloc[:, 0].astype(str).str.contains("Decision Tree", case=False)]
    if not selected_metrics.empty:
        st.write("Selected model metrics from saved artifact:")
        st.dataframe(selected_metrics, use_container_width=True)


def render_about_project():
    st.title("About Project")
    st.markdown("""
    This dashboard is built to support supply-chain professionals in identifying late-delivery risk based on historical order patterns, route conditions, customer behavior, and operational features.

    The system uses the existing trained project artifacts and does not retrain the model inside the Streamlit application. It is designed as an executive monitoring and decision-support dashboard for supply-chain risk management.
    """)

    st.subheader("Project Objective")
    st.markdown("- Predict the likelihood of late delivery for individual orders.")
    st.markdown("- Surface the major factors influencing delivery risk.")
    st.markdown("- Support logistics planning and operational intervention with relevant recommendations.")
    st.markdown("- Present a professional, portfolio-ready dashboard for stakeholders and reviewers.")


def main():
    if MODEL is None or SCALER is None:
        st.title("Model Artifacts Missing")
        st.error("The application could not load the trained model artifacts. Please ensure best_model.pkl, scaler.pkl, and categorical_encoders.pkl exist in the models folder.")
        st.stop()

    if "page" not in st.session_state:
        st.session_state.page = "Executive Dashboard"

    st.sidebar.title("SUPPLY CHAIN RISK INTELLIGENCE")
    st.sidebar.markdown("### Navigation")
    pages = [
        "Executive Dashboard",
        "Risk Prediction",
        "Risk Analytics",
        "Feature Importance",
        "Prediction History",
        "Data Explorer",
        "Model Performance",
        "About Project",
    ]
    st.session_state.page = st.sidebar.radio("Navigation", pages, index=pages.index(st.session_state.page) if st.session_state.page in pages else 0)

    if st.session_state.page == "Executive Dashboard":
        render_executive_dashboard()
    elif st.session_state.page == "Risk Prediction":
        render_prediction_page()
    elif st.session_state.page == "Risk Analytics":
        render_risk_analytics()
    elif st.session_state.page == "Feature Importance":
        render_feature_importance()
    elif st.session_state.page == "Prediction History":
        render_prediction_history()
    elif st.session_state.page == "Data Explorer":
        render_data_explorer()
    elif st.session_state.page == "Model Performance":
        render_model_performance()
    else:
        render_about_project()


if __name__ == "__main__":
    main()