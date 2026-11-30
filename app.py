
import streamlit as st
import pandas as pd
import numpy as np
import pickle

from streamlit_option_menu import option_menu


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🌌",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    with open("best_classification.pkl", "rb") as file:
        classification_model = pickle.load(file)

    with open("best_regression.pkl", "rb") as file:
        regression_model = pickle.load(file)

    with open("ohe.pkl", "rb") as file:
        encoder = pickle.load(file)

    return classification_model, regression_model, encoder


classification_model, regression_model, ohe = load_models()


# --------------------------------------------------
# COMMON FUNCTIONS
# --------------------------------------------------

def encode_class(selected_class):

    """
    Encode the selected asteroid class
    using the saved OneHotEncoder.
    """

    try:
        class_input = pd.DataFrame({
            "class": [selected_class]
        })

        encoded = ohe.transform(class_input)

    except Exception:
        # Fallback if the encoder was trained
        # without DataFrame column names
        encoded = ohe.transform(
            np.array([[selected_class]])
        )

    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(["class"])
    )

    return encoded_df


def prepare_input(input_data, model):

    """
    Align input features with the exact
    feature order used during model training.
    """

    if hasattr(model, "feature_names_in_"):

        expected_features = model.feature_names_in_

        input_data = input_data.reindex(
            columns=expected_features,
            fill_value=0
        )

    return input_data

def convert_xgboost_input(input_df, model):

    input_df = input_df.copy()

    # Convert NEO category to numerical values
    if "neo" in input_df.columns:
        input_df["neo"] = input_df["neo"].map({
            "N": 0,
            "Y": 1
        })

    # Convert calendar date columns to numerical values
    date_columns = ["epoch_cal", "tp_cal"]

    for col in date_columns:
        if col in input_df.columns:
            input_df[col] = pd.to_datetime(
                input_df[col],
                errors="coerce"
            ).map(
                lambda x: x.toordinal()
                if pd.notna(x) else np.nan
            )

    # Match the feature order used during training
    if hasattr(model, "feature_names_in_"):
        input_df = input_df.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

    # Ensure all columns are numerical
    input_df = input_df.astype(float)

    return input_df


def display_prediction(value):

    st.markdown(
        f"""
        <div style="
            background-color:#1e293b;
            padding:25px;
            border-radius:15px;
            text-align:center;
        ">
            <h2 style="color:#f8fafc;">
                Prediction Result
            </h2>
            <h1 style="color:#c084fc;">
                {value}
            </h1>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# SIDEBAR MENU
# --------------------------------------------------

with st.sidebar:

    st.title("🌌 Planetary Defense")

    selected_page = option_menu(
        menu_title="Analytics Dashboard",
        options=[
            "PHA Classification",
            "Diameter Prediction"
        ],
        icons=[
            "shield-fill",
            "globe"
        ],
        default_index=0,
        orientation="vertical",
        key="main_nav"
    )


# ==================================================
# PAGE 1: PHA CLASSIFICATION
# ==================================================

if selected_page == "PHA Classification":

    st.title("🛡️ Potentially Hazardous Asteroid Classification")

    st.write(
        "Enter the orbital and physical parameters "
        "of a Near-Earth Object to predict whether "
        "it is a Potentially Hazardous Asteroid (PHA)."
    )

    st.divider()

    # ----------------------------------------------
    # INPUT FEATURES
    # ----------------------------------------------

    st.subheader("Asteroid Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        neo = st.selectbox(
            "Near-Earth Object (NEO)",
            ["N", "Y"]
        )

        H = st.number_input(
            "Absolute Magnitude (H)",
            value=20.0
        )

        epoch = st.number_input(
            "Epoch",
            value=2459000.0
        )

        epoch_mjd = st.number_input(
            "Epoch MJD",
            value=59000.0
        )

        epoch_cal = st.text_input(
            "Epoch Calendar",
            value="2020-05-31"
        )

        e = st.number_input(
            "Eccentricity (e)",
            value=0.1
        )

        a = st.number_input(
            "Semi-major Axis (a)",
            value=1.5
        )

    with col2:

        i = st.number_input(
            "Inclination (i)",
            value=5.0
        )

        om = st.number_input(
            "Longitude of Ascending Node (om)",
            value=100.0
        )

        w = st.number_input(
            "Argument of Perihelion (w)",
            value=150.0
        )

        ma = st.number_input(
            "Mean Anomaly (ma)",
            value=50.0
        )

        ad = st.number_input(
            "Aphelion Distance (ad)",
            value=2.0
        )

        n = st.number_input(
            "Mean Motion (n)",
            value=0.5
        )

        tp = st.number_input(
            "Time of Perihelion (tp)",
            value=2459000.0
        )

    with col3:

        tp_cal = st.text_input(
            "Perihelion Calendar",
            value="2020-06-01"
        )

        per = st.number_input(
            "Orbital Period (per)",
            value=500.0
        )

        per_y = st.number_input(
            "Orbital Period (years)",
            value=1.37
        )

        moid_ld = st.number_input(
            "Minimum Orbit Intersection Distance",
            value=10.0
        )

        rms = st.number_input(
            "RMS",
            value=0.5
        )

        asteroid_class = st.selectbox(
            "Asteroid Class",
            list(ohe.categories_[0])
        )

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    if st.button(
        "Predict PHA",
        type="primary",
        use_container_width=True
    ):

        # Original numerical and categorical features
        input_df = pd.DataFrame({

            "neo": [neo],
            "H": [H],
            "epoch": [epoch],
            "epoch_mjd": [epoch_mjd],
            "epoch_cal": [epoch_cal],
            "e": [e],
            "a": [a],
            "i": [i],
            "om": [om],
            "w": [w],
            "ma": [ma],
            "ad": [ad],
            "n": [n],
            "tp": [tp],
            "tp_cal": [tp_cal],
            "per": [per],
            "per_y": [per_y],
            "moid_ld": [moid_ld],
            "rms": [rms]

        })

        # Encode asteroid class
        encoded_class = encode_class(asteroid_class)

        # Combine original features and encoded class
        final_input = pd.concat(
            [input_df, encoded_class],
            axis=1
        )

        # Match model's training feature order
        final_input = convert_xgboost_input(
            final_input,
            classification_model
        )

        prediction = classification_model.predict(
            final_input
        )[0]

        # Display result
        if str(prediction).upper() in ["1", "Y", "TRUE"]:

            display_prediction(
                "Potentially Hazardous Asteroid (PHA)"
            )

        else:

            display_prediction(
                "Non-Potentially Hazardous Asteroid"
            )


# ==================================================
# PAGE 2: DIAMETER REGRESSION
# ==================================================

elif selected_page == "Diameter Prediction":

    st.title("🌍 Asteroid Diameter Prediction")

    st.write(
        "Enter the asteroid's physical and orbital "
        "parameters to estimate its diameter."
    )

    st.divider()

    # ----------------------------------------------
    # INPUT FEATURES
    # ----------------------------------------------

    st.subheader("Asteroid Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        H = st.number_input(
            "Absolute Magnitude (H)",
            value=20.0
        )

        albedo = st.number_input(
            "Albedo",
            value=0.15,
            min_value=0.0
        )

        epoch = st.number_input(
            "Epoch",
            value=2459000.0
        )

        epoch_mjd = st.number_input(
            "Epoch MJD",
            value=59000.0
        )

        epoch_cal = st.text_input(
            "Epoch Calendar",
            value="2020-05-31"
        )

        e = st.number_input(
            "Eccentricity (e)",
            value=0.1
        )

        a = st.number_input(
            "Semi-major Axis (a)",
            value=1.5
        )

    with col2:

        i = st.number_input(
            "Inclination (i)",
            value=5.0
        )

        om = st.number_input(
            "Longitude of Ascending Node (om)",
            value=100.0
        )

        w = st.number_input(
            "Argument of Perihelion (w)",
            value=150.0
        )

        ma = st.number_input(
            "Mean Anomaly (ma)",
            value=50.0
        )

        ad = st.number_input(
            "Aphelion Distance (ad)",
            value=2.0
        )

        n = st.number_input(
            "Mean Motion (n)",
            value=0.5
        )

        tp = st.number_input(
            "Time of Perihelion (tp)",
            value=2459000.0
        )

    with col3:

        tp_cal = st.text_input(
            "Perihelion Calendar",
            value="2020-06-01"
        )

        per = st.number_input(
            "Orbital Period (per)",
            value=500.0
        )

        per_y = st.number_input(
            "Orbital Period (years)",
            value=1.37
        )

        moid_ld = st.number_input(
            "Minimum Orbit Intersection Distance",
            value=10.0
        )

        rms = st.number_input(
            "RMS",
            value=0.5
        )

        neo = st.selectbox(
            "Near-Earth Object (NEO)",
            ["N", "Y"]
        )

        pha = st.selectbox(
            "Potentially Hazardous Asteroid (PHA)",
            ["N", "Y"]
        )

        asteroid_class = st.selectbox(
            "Asteroid Class",
            list(ohe.categories_[0])
        )

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    if st.button(
        "Predict Diameter",
        type="primary",
        use_container_width=True
    ):

        # Original numerical features
        input_df = pd.DataFrame({

            "H": [H],
            "albedo": [albedo],
            "epoch": [epoch],
            "epoch_mjd": [epoch_mjd],
            "epoch_cal": [epoch_cal],
            "e": [e],
            "a": [a],
            "i": [i],
            "om": [om],
            "w": [w],
            "ma": [ma],
            "ad": [ad],
            "n": [n],
            "tp": [tp],
            "tp_cal": [tp_cal],
            "per": [per],
            "per_y": [per_y],
            "moid_ld": [moid_ld],
            "rms": [rms]

        })

        # One-hot encoding for NEO
        input_df["neo_N"] = 1 if neo == "N" else 0
        input_df["neo_Y"] = 1 if neo == "Y" else 0

        # One-hot encoding for PHA
        input_df["pha_N"] = 1 if pha == "N" else 0
        input_df["pha_Y"] = 1 if pha == "Y" else 0

        # Encode asteroid class
        encoded_class = encode_class(asteroid_class)

        # Combine all features
        final_input = pd.concat(
            [input_df, encoded_class],
            axis=1
        )

        # Match model's training feature order
        final_input = convert_xgboost_input(
            final_input,
            regression_model
        )

        prediction = regression_model.predict(
            final_input
        )[0]

        display_prediction(
            f"{prediction:.4f}"
        )

        st.info(
            "The predicted diameter is displayed "
            "in the same unit used during model training."
        )

import streamlit as st
import pandas as pd
import numpy as np
import pickle

from streamlit_option_menu import option_menu


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🌌",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    with open("best_classification.pkl", "rb") as file:
        classification_model = pickle.load(file)

    with open("best_regression.pkl", "rb") as file:
        regression_model = pickle.load(file)

    with open("ohe.pkl", "rb") as file:
        encoder = pickle.load(file)

    return classification_model, regression_model, encoder


classification_model, regression_model, ohe = load_models()


# --------------------------------------------------
# COMMON FUNCTIONS
# --------------------------------------------------

def encode_class(selected_class):

    """
    Encode the selected asteroid class
    using the saved OneHotEncoder.
    """

    try:
        class_input = pd.DataFrame({
            "class": [selected_class]
        })

        encoded = ohe.transform(class_input)

    except Exception:
        # Fallback if the encoder was trained
        # without DataFrame column names
        encoded = ohe.transform(
            np.array([[selected_class]])
        )

    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(["class"])
    )

    return encoded_df


def prepare_input(input_data, model):

    """
    Align input features with the exact
    feature order used during model training.
    """

    if hasattr(model, "feature_names_in_"):

        expected_features = model.feature_names_in_

        input_data = input_data.reindex(
            columns=expected_features,
            fill_value=0
        )

    return input_data

def convert_xgboost_input(input_df, model):

    input_df = input_df.copy()

    # Convert NEO category to numerical values
    if "neo" in input_df.columns:
        input_df["neo"] = input_df["neo"].map({
            "N": 0,
            "Y": 1
        })

    # Convert calendar date columns to numerical values
    date_columns = ["epoch_cal", "tp_cal"]

    for col in date_columns:
        if col in input_df.columns:
            input_df[col] = pd.to_datetime(
                input_df[col],
                errors="coerce"
            ).map(
                lambda x: x.toordinal()
                if pd.notna(x) else np.nan
            )

    # Match the feature order used during training
    if hasattr(model, "feature_names_in_"):
        input_df = input_df.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

    # Ensure all columns are numerical
    input_df = input_df.astype(float)

    return input_df


def display_prediction(value):

    st.markdown(
        f"""
        <div style="
            background-color:#1e293b;
            padding:25px;
            border-radius:15px;
            text-align:center;
        ">
            <h2 style="color:#f8fafc;">
                Prediction Result
            </h2>
            <h1 style="color:#c084fc;">
                {value}
            </h1>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# SIDEBAR MENU
# --------------------------------------------------

with st.sidebar:

    st.title("🌌 Planetary Defense")

    selected_page = option_menu(
        menu_title="Analytics Dashboard",
        options=[
            "PHA Classification",
            "Diameter Prediction"
        ],
        icons=[
            "shield-fill",
            "globe"
        ],
        default_index=0,
        orientation="vertical"
    )


# ==================================================
# PAGE 1: PHA CLASSIFICATION
# ==================================================

if selected_page == "PHA Classification":

    st.title("🛡️ Potentially Hazardous Asteroid Classification")

    st.write(
        "Enter the orbital and physical parameters "
        "of a Near-Earth Object to predict whether "
        "it is a Potentially Hazardous Asteroid (PHA)."
    )

    st.divider()

    # ----------------------------------------------
    # INPUT FEATURES
    # ----------------------------------------------

    st.subheader("Asteroid Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        neo = st.selectbox(
            "Near-Earth Object (NEO)",
            ["N", "Y"],
            key="neo_select_predict"
        )

        H = st.number_input(
            "Absolute Magnitude (H)",
            value=20.0,
            key = '1'
        )

        epoch = st.number_input(
            "Epoch",
            value=2459000.0,
            key = '2'
        )

        epoch_mjd = st.number_input(
            "Epoch MJD",
            value=59000.0,
            key = '3'
        )

        epoch_cal = st.text_input(
            "Epoch Calendar",
            value="2020-05-31",
            key = '4'
        )

        e = st.number_input(
            "Eccentricity (e)",
            value=0.1,
            key = '5'
        )

        a = st.number_input(
            "Semi-major Axis (a)",
            value=1.5,
            key = '6'
        )

    with col2:

        i = st.number_input(
            "Inclination (i)",
            value=5.0,
            key = '7'
        )

        om = st.number_input(
            "Longitude of Ascending Node (om)",
            value=100.0,
            key = '8'
        )

        w = st.number_input(
            "Argument of Perihelion (w)",
            value=150.0,
            key = '9'
        )

        ma = st.number_input(
            "Mean Anomaly (ma)",
            value=50.0,
            key = '10'
        )

        ad = st.number_input(
            "Aphelion Distance (ad)",
            value=2.0,
            key = '11'
        )

        n = st.number_input(
            "Mean Motion (n)",
            value=0.5,
            key = '12'
        )

        tp = st.number_input(
            "Time of Perihelion (tp)",
            value=2459000.0,
            key = '13'
        )

    with col3:

        tp_cal = st.text_input(
            "Perihelion Calendar",
            value="2020-06-01",
            key = '14'
        )

        per = st.number_input(
            "Orbital Period (per)",
            value=500.0,
            key = '15'
        )

        per_y = st.number_input(
            "Orbital Period (years)",
            value=1.37,
            key = '16'
        )

        moid_ld = st.number_input(
            "Minimum Orbit Intersection Distance",
            value=10.0,
            key = '17'
        )

        rms = st.number_input(
            "RMS",
            value=0.5,
            key = '18'
        )

        asteroid_class = st.selectbox(
            "Asteroid Class",
            list(ohe.categories_[0]),
            key="neo_asteroid_predict"
        )

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    if st.button(
        "Predict PHA",
        type="primary",
        use_container_width=True
    ):

        # Original numerical and categorical features
        input_df = pd.DataFrame({

            "neo": [neo],
            "H": [H],
            "epoch": [epoch],
            "epoch_mjd": [epoch_mjd],
            "epoch_cal": [epoch_cal],
            "e": [e],
            "a": [a],
            "i": [i],
            "om": [om],
            "w": [w],
            "ma": [ma],
            "ad": [ad],
            "n": [n],
            "tp": [tp],
            "tp_cal": [tp_cal],
            "per": [per],
            "per_y": [per_y],
            "moid_ld": [moid_ld],
            "rms": [rms]

        })

        # Encode asteroid class
        encoded_class = encode_class(asteroid_class)

        # Combine original features and encoded class
        final_input = pd.concat(
            [input_df, encoded_class],
            axis=1
        )

        # Match model's training feature order
        final_input = convert_xgboost_input(
            final_input,
            classification_model
        )

        prediction = classification_model.predict(
            final_input
        )[0]

        # Display result
        if str(prediction).upper() in ["1", "Y", "TRUE"]:

            display_prediction(
                "Potentially Hazardous Asteroid (PHA)"
            )

        else:

            display_prediction(
                "Non-Potentially Hazardous Asteroid"
            )


# ==================================================
# PAGE 2: DIAMETER REGRESSION
# ==================================================

elif selected_page == "Diameter Prediction":

    st.title("🌍 Asteroid Diameter Prediction")

    st.write(
        "Enter the asteroid's physical and orbital "
        "parameters to estimate its diameter."
    )

    st.divider()

    # ----------------------------------------------
    # INPUT FEATURES
    # ----------------------------------------------

    st.subheader("Asteroid Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        H = st.number_input(
            "Absolute Magnitude (H)",
            value=20.0,
            key = '20'
        )

        albedo = st.number_input(
            "Albedo",
            value=0.15,
            min_value=0.0,
            key ='21'
        )

        epoch = st.number_input(
            "Epoch",
            value=2459000.0,
            key = '22'
        )

        epoch_mjd = st.number_input(
            "Epoch MJD",
            value=59000.0,
            key = '23'
        )

        epoch_cal = st.text_input(
            "Epoch Calendar",
            value="2020-05-31",
            key = '24'
        )

        e = st.number_input(
            "Eccentricity (e)",
            value=0.1,
            key ='25'
        )

        a = st.number_input(
            "Semi-major Axis (a)",
            value=1.5,
            key = '26'
        )

    with col2:

        i = st.number_input(
            "Inclination (i)",
            value=5.0,
            key = '27'
        )

        om = st.number_input(
            "Longitude of Ascending Node (om)",
            value=100.0,
            key = '28'
        )

        w = st.number_input(
            "Argument of Perihelion (w)",
            value=150.0,
            key = '29'
        )

        ma = st.number_input(
            "Mean Anomaly (ma)",
            value=50.0,
            key = '30'
        )

        ad = st.number_input(
            "Aphelion Distance (ad)",
            value=2.0,
            key = '31'
        )

        n = st.number_input(
            "Mean Motion (n)",
            value=0.5,
            key = '32'
        )

        tp = st.number_input(
            "Time of Perihelion (tp)",
            value=2459000.0,
            key ='33'
        )

    with col3:

        tp_cal = st.text_input(
            "Perihelion Calendar",
            value="2020-06-01",
            key = '34'
        )

        per = st.number_input(
            "Orbital Period (per)",
            value=500.0,
            key = '35'
        )

        per_y = st.number_input(
            "Orbital Period (years)",
            value=1.37,
            key = '36'
        )

        moid_ld = st.number_input(
            "Minimum Orbit Intersection Distance",
            value=10.0,
            key = '37'
        )

        rms = st.number_input(
            "RMS",
            value=0.5,
            key = '38'
        )

        neo = st.selectbox(
            "Near-Earth Object (NEO)",
            ["N", "Y"],
            key="neo_select_predict2",
        )

        pha = st.selectbox(
            "Potentially Hazardous Asteroid (PHA)",
            ["N", "Y"],
            key="neo_select_hazard",
        )

        asteroid_class = st.selectbox(
            "Asteroid Class",
            list(ohe.categories_[0]),
            key="neo_select_asteroid",
        )

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    if st.button(
        "Predict Diameter",
        type="primary",
        use_container_width=True
    ):

        # Original numerical features
        input_df = pd.DataFrame({

            "H": [H],
            "albedo": [albedo],
            "epoch": [epoch],
            "epoch_mjd": [epoch_mjd],
            "epoch_cal": [epoch_cal],
            "e": [e],
            "a": [a],
            "i": [i],
            "om": [om],
            "w": [w],
            "ma": [ma],
            "ad": [ad],
            "n": [n],
            "tp": [tp],
            "tp_cal": [tp_cal],
            "per": [per],
            "per_y": [per_y],
            "moid_ld": [moid_ld],
            "rms": [rms]

        })

        # One-hot encoding for NEO
        input_df["neo_N"] = 1 if neo == "N" else 0
        input_df["neo_Y"] = 1 if neo == "Y" else 0

        # One-hot encoding for PHA
        input_df["pha_N"] = 1 if pha == "N" else 0
        input_df["pha_Y"] = 1 if pha == "Y" else 0

        # Encode asteroid class
        encoded_class = encode_class(asteroid_class)

        # Combine all features
        final_input = pd.concat(
            [input_df, encoded_class],
            axis=1
        )

        # Match model's training feature order
        final_input = convert_xgboost_input(
            final_input,
            regression_model
        )

        prediction = regression_model.predict(
            final_input
        )[0]

        display_prediction(
            f"{prediction:.4f}"
        )

        st.info(
            "The predicted diameter is displayed "
            "in the same unit used during model training."
        )
