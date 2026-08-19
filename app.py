import os
import joblib
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="APL Logistics - Late Delivery Prediction",
    page_icon="🚚",
    layout="wide"
)


# =========================================================
# FILE PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "scaler.pkl"
)

ENCODER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "categorical_encoders.pkl"
)

FEATURE_IMPORTANCE_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "feature_importance.csv"
)


# =========================================================
# CHECK FILES
# =========================================================

for file_path in [
    MODEL_PATH,
    SCALER_PATH,
    ENCODER_PATH
]:

    if not os.path.exists(file_path):

        st.error(
            f"Required file not found:\n{file_path}"
        )

        st.stop()


# =========================================================
# LOAD RESOURCES
# =========================================================

@st.cache_resource
def load_resources():

    model = joblib.load(
        MODEL_PATH
    )

    scaler = joblib.load(
        SCALER_PATH
    )

    encoders = joblib.load(
        ENCODER_PATH
    )

    return model, scaler, encoders


try:

    model, scaler, encoders = (
        load_resources()
    )

except Exception as error:

    st.error(
        f"Unable to load model resources: {error}"
    )

    st.stop()


# =========================================================
# LOAD FEATURE IMPORTANCE
# =========================================================

@st.cache_data
def load_feature_importance():

    if not os.path.exists(
        FEATURE_IMPORTANCE_PATH
    ):
        return None

    try:

        return pd.read_csv(
            FEATURE_IMPORTANCE_PATH
        )

    except Exception:

        return None


feature_importance_df = (
    load_feature_importance()
)


# =========================================================
# EXACT TRAINING FEATURES
# =========================================================

FEATURE_NAMES = list(
    scaler.feature_names_in_
)


# =========================================================
# CLEAN DISPLAY NAMES
#
# ONLY USED FOR UI
#
# THE ACTUAL ENCODER VALUES ARE NEVER MODIFIED
# =========================================================

DISPLAY_FIXES = {

    # -----------------------------------------------------
    # Countries
    # -----------------------------------------------------

    "Afganistï¿½n":
        "Afganistán",

    "Arabia Saudï¿½":
        "Arabia Saudí",

    "Azerbaiyï¿½n":
        "Azerbaiyán",

    "Bangladï¿½s":
        "Bangladés",

    "Barï¿½in":
        "Baréin",

    "Benï¿½n":
        "Benín",

    "Butï¿½n":
        "Bután",

    "Bï¿½lgica":
        "Bélgica",

    "Camerï¿½n":
        "Camerún",

    "Emiratos ï¿½rabes Unidos":
        "Emiratos Árabes Unidos",

    "Espaï¿½a":
        "España",

    "Etiopï¿½a":
        "Etiopía",

    "Haitï¿½":
        "Haití",

    "Hungrï¿½a":
        "Hungría",

    "Irï¿½n":
        "Irán",

    "Japï¿½n":
        "Japón",

    "Kazajistï¿½n":
        "Kazajistán",

    "Kirguistï¿½n":
        "Kirguistán",

    "Lï¿½bano":
        "Líbano",

    "Mï¿½xico":
        "México",

    "Nï¿½ger":
        "Níger",

    "Omï¿½n":
        "Omán",

    "Pakistï¿½n":
        "Pakistán",

    "Papï¿½a Nueva Guinea":
        "Papúa Nueva Guinea",

    "Paï¿½ses Bajos":
        "Países Bajos",

    "Perï¿½":
        "Perú",

    "Repï¿½blica Centroafricana":
        "República Centroafricana",

    "Repï¿½blica Checa":
        "República Checa",

    "Repï¿½blica Democrï¿½tica del Congo":
        "República Democrática del Congo",

    "Repï¿½blica Dominicana":
        "República Dominicana",

    "Repï¿½blica de Gambia":
        "República de Gambia",

    "Repï¿½blica del Congo":
        "República del Congo",

    "Sï¿½hara Occidental":
        "Sáhara Occidental",

    "Sudï¿½n":
        "Sudán",

    "Sudï¿½n del Sur":
        "Sudán del Sur",

    "Taiwï¿½n":
        "Taiwán",

    "Tayikistï¿½n":
        "Tayikistán",

    "Tï¿½nez":
        "Túnez",

    "Turkmenistï¿½n":
        "Turkmenistán",

    "Turquï¿½a":
        "Turquía",

    "Uzbekistï¿½n":
        "Uzbekistán",

    "Yibuti":
        "Yibuti"
}


# =========================================================
# DISPLAY VALUE
# =========================================================

def display_value(
    raw_value
):

    return DISPLAY_FIXES.get(
        raw_value,
        raw_value
    )


# =========================================================
# GET CLEAN SORTED OPTIONS
# =========================================================

def get_options(
    column
):

    encoder = encoders.get(
        column
    )

    if not isinstance(
        encoder,
        dict
    ):

        return []

    options = []

    for raw_value in encoder.keys():

        options.append(
            {
                "raw": raw_value,
                "display": display_value(
                    raw_value
                )
            }
        )

    # -----------------------------------------------------
    # Sort by what user sees
    # -----------------------------------------------------

    options.sort(
        key=lambda item:
        item["display"].lower()
    )

    return options


# =========================================================
# ENCODE DISPLAY VALUE
# =========================================================

def encode_display_value(
    column,
    selected_display
):

    encoder = encoders.get(
        column
    )

    if not isinstance(
        encoder,
        dict
    ):

        return selected_display

    # -----------------------------------------------------
    # Find original encoder key
    # -----------------------------------------------------

    for raw_value, encoded_value in (
        encoder.items()
    ):

        if display_value(
            raw_value
        ) == selected_display:

            return encoded_value

    raise ValueError(
        f"Could not encode '{selected_display}' "
        f"for feature '{column}'."
    )


# =========================================================
# CREATE SELECTBOX
# =========================================================

def clean_selectbox(
    label,
    column
):

    options = get_options(
        column
    )

    if not options:

        return 0

    display_options = [
        item["display"]
        for item in options
    ]

    selected = st.selectbox(
        label,
        display_options
    )

    return encode_display_value(
        column,
        selected
    )


# =========================================================
# RISK RECOMMENDATION
# =========================================================

def get_recommendation(
    risk_level
):

    if risk_level == "HIGH":

        return (
            "🔴 **Immediate Attention Recommended**",
            "The shipment has a high predicted probability "
            "of late delivery.",
            [
                "Monitor the shipment proactively.",
                "Review carrier and route conditions.",
                "Consider priority handling.",
                "Evaluate alternative routing if required.",
                "Notify the customer proactively."
            ]
        )

    if risk_level == "MEDIUM":

        return (
            "🟡 **Shipment Monitoring Recommended**",
            "The shipment has a moderate predicted probability "
            "of late delivery.",
            [
                "Monitor shipment status.",
                "Review carrier performance.",
                "Check the scheduled delivery timeline.",
                "Monitor route and regional conditions."
            ]
        )

    return (
        "🟢 **Normal Shipment Monitoring**",
        "The shipment has a low predicted probability "
        "of late delivery.",
        [
            "Continue normal shipment monitoring.",
            "Maintain the planned delivery process."
        ]
    )


# =========================================================
# HEADER
# =========================================================

st.title(
    "🚚 APL Logistics"
)

st.subheader(
    "Machine Learning-Based Late Delivery Risk Prediction"
)

st.write(
    "Predict the probability of a shipment being delivered "
    "late using the trained Decision Tree model."
)

st.divider()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header(
        "📊 Model Information"
    )

    st.success(
        "Model Loaded"
    )

    st.info(
        f"Model: {type(model).__name__}"
    )

    st.info(
        f"Features: {len(FEATURE_NAMES)}"
    )

    st.divider()

    st.markdown(
        """
        ### Risk Levels

        🟢 **LOW**  
        Probability < 40%

        🟡 **MEDIUM**  
        Probability 40–69%

        🔴 **HIGH**  
        Probability ≥ 70%
        """
    )


# =========================================================
# FORM
# =========================================================

st.header(
    "📦 Shipment Information"
)

with st.form(
    "prediction_form"
):

    # =====================================================
    # ORDER DETAILS
    # =====================================================

    st.subheader(
        "1️⃣ Order Details"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        type_value = clean_selectbox(
            "Order Type",
            "Type"
        )

    with col2:

        shipping_mode = clean_selectbox(
            "Shipping Mode",
            "Shipping Mode"
        )

    with col3:

        scheduled_days = st.number_input(
            "Days for Shipment (Scheduled)",
            min_value=0,
            max_value=30,
            value=4
        )


    # =====================================================
    # CUSTOMER DETAILS
    # =====================================================

    st.subheader(
        "2️⃣ Customer Information"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        customer_country = clean_selectbox(
            "Customer Country",
            "Customer Country"
        )

    with col2:

        customer_city = clean_selectbox(
            "Customer City",
            "Customer City"
        )

    with col3:

        customer_state = clean_selectbox(
            "Customer State",
            "Customer State"
        )


    col1, col2, col3 = st.columns(3)

    with col1:

        customer_segment = clean_selectbox(
            "Customer Segment",
            "Customer Segment"
        )

    with col2:

        department_name = clean_selectbox(
            "Department Name",
            "Department Name"
        )

    with col3:

        department_id = st.number_input(
            "Department ID",
            min_value=0,
            value=1
        )


    # =====================================================
    # PRODUCT DETAILS
    # =====================================================

    st.subheader(
        "3️⃣ Product Information"
    )

    col1, col2 = st.columns(2)

    with col1:

        category_name = clean_selectbox(
            "Category Name",
            "Category Name"
        )

    with col2:

        product_name = clean_selectbox(
            "Product Name",
            "Product Name"
        )


    col1, col2, col3 = st.columns(3)

    with col1:

        category_id = st.number_input(
            "Category ID",
            min_value=0,
            value=1
        )

    with col2:

        product_price = st.number_input(
            "Product Price",
            min_value=0.0,
            value=100.0,
            step=10.0
        )

    with col3:

        order_item_product_price = st.number_input(
            "Order Item Product Price",
            min_value=0.0,
            value=100.0,
            step=10.0
        )


    # =====================================================
    # ORDER LOCATION
    # =====================================================

    st.subheader(
        "4️⃣ Order Location"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        order_country = clean_selectbox(
            "Order Country",
            "Order Country"
        )

    with col2:

        order_city = clean_selectbox(
            "Order City",
            "Order City"
        )

    with col3:

        order_state = clean_selectbox(
            "Order State",
            "Order State"
        )


    col1, col2, col3 = st.columns(3)

    with col1:

        market = clean_selectbox(
            "Market",
            "Market"
        )

    with col2:

        order_region = clean_selectbox(
            "Order Region",
            "Order Region"
        )

    with col3:

        latitude = st.number_input(
            "Latitude",
            value=10.0,
            format="%.6f"
        )


    longitude = st.number_input(
        "Longitude",
        value=78.0,
        format="%.6f"
    )


    # =====================================================
    # FINANCIAL DETAILS
    # =====================================================

    st.subheader(
        "5️⃣ Order & Financial Information"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        quantity = st.number_input(
            "Order Item Quantity",
            min_value=1,
            value=1
        )

    with col2:

        sales = st.number_input(
            "Sales",
            min_value=0.0,
            value=100.0,
            step=10.0
        )

    with col3:

        sales_per_customer = st.number_input(
            "Sales per Customer",
            min_value=0.0,
            value=200.0,
            step=10.0
        )


    col1, col2, col3 = st.columns(3)

    with col1:

        discount = st.number_input(
            "Order Item Discount",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

    with col2:

        discount_rate = st.number_input(
            "Order Item Discount Rate",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.01
        )

    with col3:

        order_item_total = st.number_input(
            "Order Item Total",
            min_value=0.0,
            value=90.0,
            step=10.0
        )


    col1, col2, col3 = st.columns(3)

    with col1:

        profit_ratio = st.number_input(
            "Order Item Profit Ratio",
            value=0.20,
            step=0.01
        )

    with col2:

        benefit = st.number_input(
            "Benefit per Order",
            value=50.0,
            step=10.0
        )

    with col3:

        profit_per_order = st.number_input(
            "Order Profit per Order",
            value=20.0,
            step=10.0
        )


    # =====================================================
    # SUBMIT
    # =====================================================

    st.divider()

    submitted = st.form_submit_button(
        "🚀 Predict Delivery Risk",
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

if submitted:

    try:

        # =================================================
        # BUILD INPUT
        # =================================================

        input_data = {

            "Type":
                type_value,

            "Days for shipment (scheduled)":
                scheduled_days,

            "Benefit per order":
                benefit,

            "Sales per customer":
                sales_per_customer,

            "Category Id":
                category_id,

            "Category Name":
                category_name,

            "Customer City":
                customer_city,

            "Customer Country":
                customer_country,

            "Customer Segment":
                customer_segment,

            "Customer State":
                customer_state,

            "Department Id":
                department_id,

            "Department Name":
                department_name,

            "Latitude":
                latitude,

            "Longitude":
                longitude,

            "Market":
                market,

            "Order City":
                order_city,

            "Order Country":
                order_country,

            "Order Item Discount":
                discount,

            "Order Item Discount Rate":
                discount_rate,

            "Order Item Product Price":
                order_item_product_price,

            "Order Item Profit Ratio":
                profit_ratio,

            "Order Item Quantity":
                quantity,

            "Sales":
                sales,

            "Order Item Total":
                order_item_total,

            "Order Profit Per Order":
                profit_per_order,

            "Order Region":
                order_region,

            "Order State":
                order_state,

            "Product Name":
                product_name,

            "Product Price":
                product_price,

            "Shipping Mode":
                shipping_mode
        }


        # =================================================
        # DATAFRAME
        # =================================================

        input_df = pd.DataFrame(
            [input_data]
        )

        input_df = input_df[
            FEATURE_NAMES
        ]

        input_df = input_df.apply(
            pd.to_numeric,
            errors="raise"
        )


        # =================================================
        # SCALE
        # =================================================

        scaled_data = scaler.transform(
            input_df
        )


        # =================================================
        # PREDICT
        # =================================================

        prediction = model.predict(
            scaled_data
        )[0]


        # =================================================
        # PROBABILITY
        # =================================================

        probability = None

        if hasattr(
            model,
            "predict_proba"
        ):

            probability = (
                model
                .predict_proba(
                    scaled_data
                )[0][1]
            )


        # =================================================
        # STATUS
        # =================================================

        if prediction == 1:

            delivery_status = (
                "LATE DELIVERY"
            )

        else:

            delivery_status = (
                "ON-TIME DELIVERY"
            )


        # =================================================
        # RISK
        # =================================================

        if probability is None:

            risk_level = "UNKNOWN"

        elif probability >= 0.70:

            risk_level = "HIGH"

        elif probability >= 0.40:

            risk_level = "MEDIUM"

        else:

            risk_level = "LOW"


        # =================================================
        # RESULT
        # =================================================

        st.divider()

        st.header(
            "🎯 Prediction Result"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Delivery Status",
                delivery_status
            )

        with col2:

            st.metric(
                "Late Probability",
                (
                    f"{probability * 100:.2f}%"
                    if probability is not None
                    else "N/A"
                )
            )

        with col3:

            st.metric(
                "Risk Level",
                risk_level
            )


        if prediction == 1:

            st.error(
                "🔴 This shipment is predicted "
                "to have a late delivery risk."
            )

        else:

            st.success(
                "🟢 This shipment is predicted "
                "to arrive on time."
            )


        # =================================================
        # PROBABILITY
        # =================================================

        if probability is not None:

            st.subheader(
                "📈 Late Delivery Probability"
            )

            st.progress(
                float(probability)
            )


        # =================================================
        # RECOMMENDATION
        # =================================================

        st.divider()

        st.header(
            "💡 Recommended Action"
        )

        title, message, actions = (
            get_recommendation(
                risk_level
            )
        )

        if risk_level == "HIGH":

            st.error(title)

        elif risk_level == "MEDIUM":

            st.warning(title)

        else:

            st.success(title)

        st.write(
            message
        )

        for action in actions:

            st.markdown(
                f"- {action}"
            )


        # =================================================
        # EXPLAINABILITY
        # =================================================

        st.divider()

        st.header(
            "🔍 Model Explainability"
        )

        if feature_importance_df is not None:

            importance_df = (
                feature_importance_df
                .copy()
            )

            if (
                "Feature" in
                importance_df.columns
                and
                "Importance" in
                importance_df.columns
            ):

                importance_df = (
                    importance_df
                    .sort_values(
                        "Importance",
                        ascending=False
                    )
                )

                importance_df[
                    "Importance (%)"
                ] = (
                    importance_df[
                        "Importance"
                    ] * 100
                ).round(2)


                st.dataframe(
                    importance_df[
                        [
                            "Feature",
                            "Importance (%)"
                        ]
                    ].head(10),
                    use_container_width=True,
                    hide_index=True
                )


        # =================================================
        # SUMMARY
        # =================================================

        st.divider()

        st.header(
            "📋 Prediction Summary"
        )

        summary = pd.DataFrame({

            "Parameter": [

                "Delivery Status",

                "Late Probability",

                "Risk Level",

                "Prediction Class"
            ],

            "Result": [

                delivery_status,

                (
                    f"{probability * 100:.2f}%"
                    if probability is not None
                    else "N/A"
                ),

                risk_level,

                int(prediction)
            ]
        })


        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )


    except Exception as error:

        st.error(
            "Prediction failed."
        )

        st.exception(
            error
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "APL Logistics | Machine Learning-Based "
    "Late Delivery Risk Prediction"
)