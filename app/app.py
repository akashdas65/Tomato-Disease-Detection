
import os
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TomatoAI | Disease Detection",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

IMAGE_SIZE = (256, 256)

CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

DISPLAY_NAMES = {
    "Tomato___Bacterial_spot": "Bacterial Spot",
    "Tomato___Early_blight": "Early Blight",
    "Tomato___Late_blight": "Late Blight",
    "Tomato___Leaf_Mold": "Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider Mites",
    "Tomato___Target_Spot": "Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato___healthy": "Healthy Leaf"
}

MODEL_METRICS = {
    "Custom CNN": {"accuracy": 96.20, "f1": 96.21},
    "MobileNetV2": {"accuracy": 92.40, "f1": 92.41},
    "SVM": {"accuracy": 83.80, "f1": 83.70},
    "KNN": {"accuracy": 73.00, "f1": 71.98},
    "Random Forest": {"accuracy": 71.60, "f1": 71.06}
}


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0b1410;
    color: #edf7ef;
}

[data-testid="stSidebar"] {
    background: #101e17;
    border-right: 1px solid #243b2d;
}

[data-testid="stSidebar"] * {
    color: #e4f1e7;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #173e2b, #10271d 65%, #183b2a);
    border: 1px solid #315a40;
    border-radius: 22px;
    padding: 34px;
    margin-bottom: 28px;
}

.hero-label {
    color: #8ee0a9;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: #ffffff;
    font-size: clamp(30px, 4vw, 48px);
    font-weight: 800;
    margin: 12px 0;
}

.hero p {
    color: #c1d9c9;
    font-size: 16px;
    max-width: 650px;
    line-height: 1.7;
}

.section-title {
    color: #f0f7f1;
    font-size: 23px;
    font-weight: 700;
    margin: 25px 0 15px;
}

.metric-card {
    background: #14251b;
    border: 1px solid #294733;
    border-radius: 16px;
    padding: 21px;
    min-height: 115px;
}

.metric-label {
    color: #9bb6a2;
    font-size: 13px;
}

.metric-value {
    color: #8ce0a7;
    font-size: 29px;
    font-weight: 800;
    margin-top: 7px;
}

.info-card {
    background: #14251b;
    border: 1px solid #294733;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(120deg, #143b28, #10281d);
    border: 1px solid #3c8155;
    border-radius: 18px;
    padding: 26px;
    margin-top: 20px;
}

.result-label {
    color: #9ce8b3;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-name {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.stButton > button {
    background: linear-gradient(90deg, #2d9b5a, #39bd70);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 12px 22px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #43ce7d;
    color: white;
    border: none;
    transform: translateY(-2px);
}

div[data-testid="stFileUploader"] {
    background: #14251b;
    border: 1px dashed #4d805d;
    border-radius: 15px;
    padding: 15px;
}

div[data-baseweb="select"] > div {
    background: #17271d;
    border-color: #35513d;
}

hr {
    border-color: #294333;
}

.small-muted {
    color: #91a99a;
    font-size: 13px;
}

[data-testid="stImage"] {
    border-radius: 14px;
    overflow: hidden;
}

@media (max-width: 768px) {
    .hero {
        padding: 22px;
    }

    .hero h1 {
        font-size: 30px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    cnn = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "custom_cnn.keras")
    )

    mobilenet = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "mobilenetv2.keras"),
        custom_objects={
            "preprocess_input": preprocess_input
        }
    )

    knn = joblib.load(os.path.join(MODEL_DIR, "knn.pkl"))
    svm = joblib.load(os.path.join(MODEL_DIR, "svm.pkl"))
    random_forest = joblib.load(
        os.path.join(MODEL_DIR, "random_forest.pkl")
    )

    # Original ImageNet MobileNetV2 feature extractor.
    # This must match the feature extractor used during
    # KNN, SVM and Random Forest training.

    feature_extractor = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(256, 256, 3),
        pooling="avg"
    )

    return {
        "Custom CNN": cnn,
        "MobileNetV2": mobilenet,
        "KNN": knn,
        "SVM": svm,
        "Random Forest": random_forest,
        "Feature Extractor": feature_extractor
    }


# =========================================================
# 5. IMAGE PROCESSING
# =========================================================

def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)

    return np.expand_dims(image_array, axis=0)


# =========================================================
# 6. PREDICTION FUNCTION
# =========================================================

def predict_disease(image_array, selected_model, models):

    if selected_model in ["Custom CNN", "MobileNetV2"]:

        model = models[selected_model]

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))
        score = float(predictions[predicted_index]) * 100

        return (
            DISPLAY_NAMES[CLASS_NAMES[predicted_index]],
            score,
            "Model prediction score",
            True
        )

    # Traditional ML feature extraction
    features = models["Feature Extractor"].predict(
        image_array,
        verbose=0
    )

    model = models[selected_model]

    predicted_index = int(model.predict(features)[0])

    predicted_name = DISPLAY_NAMES[
        CLASS_NAMES[predicted_index]
    ]

    if selected_model in ["KNN", "Random Forest"]:

        probabilities = model.predict_proba(features)[0]
        score = float(probabilities[predicted_index]) * 100

        return (
            predicted_name,
            score,
            "Predicted-class probability",
            True
        )

    # SVM was trained without probability=True.
    # Its decision score is NOT a probability.

    decision_scores = model.decision_function(features)

    if np.ndim(decision_scores) == 1:
        score = float(decision_scores[0])
    else:
        score = float(decision_scores[0][predicted_index])

    return (
        predicted_name,
        score,
        "SVM decision score (not probability)",
        False
    )


# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        "<h1 style='color:#8ce0a7;'>🍅 TomatoAI</h1>",
        unsafe_allow_html=True
    )

    st.caption("INTELLIGENT PLANT HEALTH SYSTEM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Disease Detection",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### System Status")
    st.success("Application Online")

    st.markdown(
        "<p class='small-muted'>"
        "AI-powered tomato leaf classification"
        "</p>",
        unsafe_allow_html=True
    )


# =========================================================
# 8. LOAD MODELS
# =========================================================

try:
    with st.spinner("Loading AI models..."):
        models = load_models()

except Exception as error:
    st.error("Unable to load the models.")
    st.exception(error)
    st.stop()


# =========================================================
# 9. DASHBOARD PAGE
# =========================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">AI • MACHINE LEARNING • AGRICULTURE</div>
        <h1>Smart Tomato Disease Detection</h1>
        <p>
        Detect tomato leaf diseases using deep learning and
        machine learning models. Upload a leaf image to analyze
        its condition and get an instant classification.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "Total Classes", "10"),
        (c2, "AI Models", "5"),
        (c3, "Best Test Accuracy", "96.20%"),
        (c4, "Image Resolution", "256 × 256")
    ]

    for col, label, value in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Available AI Models</div>',
        unsafe_allow_html=True
    )

    model_cols = st.columns(3)

    model_descriptions = [
        ("🧠 Custom CNN", "Custom-built convolutional neural network."),
        ("📱 MobileNetV2", "Transfer learning with fine-tuning."),
        ("📈 SVM", "Support Vector Machine classifier."),
        ("🔍 KNN", "K-Nearest Neighbors classifier."),
        ("🌳 Random Forest", "Ensemble-based classification.")
    ]

    for index, (name, description) in enumerate(model_descriptions):
        with model_cols[index % 3]:
            st.markdown(f"""
            <div class="info-card">
                <h4>{name}</h4>
                <p class="small-muted">{description}</p>
            </div>
            """, unsafe_allow_html=True)

    if st.button("Start Disease Detection", use_container_width=True):
        st.session_state["page"] = "Disease Detection"
        st.rerun()


# =========================================================
# 10. DISEASE DETECTION PAGE
# =========================================================

elif page == "Disease Detection":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">IMAGE ANALYSIS</div>
        <h1>Detect Tomato Disease</h1>
        <p>
        Upload a clear tomato leaf image. Select an AI model
        and run the analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.markdown("### 01. Upload Leaf Image")

        uploaded_file = st.file_uploader(
            "Choose a JPG, JPEG or PNG image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Tomato Leaf",
                use_container_width=True
            )

        else:
            image = None

            st.info(
                "Upload a tomato leaf image to start analysis."
            )

    with right:

        st.markdown("### 02. Configure Analysis")

        selected_model = st.selectbox(
            "Select AI Model",
            [
                "Custom CNN",
                "MobileNetV2",
                "SVM",
                "KNN",
                "Random Forest"
            ]
        )

        st.markdown(
            "<div class='small-muted'>"
            "Choose the model you want to use for classification."
            "</div>",
            unsafe_allow_html=True
        )

        st.write("")

        detect_button = st.button(
            "🔍 Analyze Leaf",
            use_container_width=True,
            disabled=image is None
        )

    if detect_button and image is not None:

        with st.spinner("Analyzing leaf image..."):

            image_array = prepare_image(image)

            predicted_class, score, score_label, is_probability = (
                predict_disease(
                    image_array,
                    selected_model,
                    models
                )
            )

        st.markdown("---")
        st.markdown("### 03. Prediction Result")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Detected Class</div>
            <div class="result-name">🍃 {predicted_class}</div>
        </div>
        """, unsafe_allow_html=True)

        r1, r2 = st.columns(2)

        with r1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Selected Model</div>
                    <div class="metric-value" style="font-size:22px;">
                        {selected_model}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with r2:
            if is_probability:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{score_label}</div>
                        <div class="metric-value">{score:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{score_label}</div>
                        <div class="metric-value">{score:.4f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        if not is_probability:
            st.info(
                "SVM decision score is not a probability or "
                "confidence percentage."
            )

        if predicted_class == "Healthy Leaf":
            st.success("The model classified this leaf as healthy.")
        else:
            st.warning(
                f"The model classified this leaf as {predicted_class}."
            )

        st.caption(
            "AI prediction is an image-based classification, "
            "not a substitute for expert agricultural diagnosis."
        )


# =========================================================
# 11. MODEL PERFORMANCE PAGE
# =========================================================

elif page == "Model Performance":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">MODEL EVALUATION</div>
        <h1>Model Performance</h1>
        <p>
        Compare the test-set accuracy and macro F1-score
        of all five trained models.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Accuracy Comparison")

    accuracy_data = {
        "Model": list(MODEL_METRICS.keys()),
        "Test Accuracy (%)": [
            value["accuracy"] for value in MODEL_METRICS.values()
        ]
    }

    st.bar_chart(
        accuracy_data,
        x="Model",
        y="Test Accuracy (%)",
        color="#39bd70"
    )

    st.markdown("### Detailed Metrics")

    st.dataframe(
        [
            {
                "Model": name,
                "Test Accuracy (%)": values["accuracy"],
                "Macro F1 (%)": values["f1"]
            }
            for name, values in MODEL_METRICS.items()
        ],
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Note: These are the recorded results from the project's "
        "evaluation. The test dataset was used during model "
        "comparison and should not be described as an untouched "
        "independent holdout set."
    )


# =========================================================
# 12. ABOUT PROJECT PAGE
# =========================================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">ABOUT THE PROJECT</div>
        <h1>About TomatoAI</h1>
        <p>
        A machine learning and deep learning project designed
        to classify tomato leaf diseases from images.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Information")

    st.markdown("""
    <div class="info-card">
        <h4>🎯 Objective</h4>
        <p class="small-muted">
        Build an image classification system that identifies
        ten tomato leaf categories using trained AI models.
        </p>
    </div>

    <div class="info-card">
        <h4>🧠 Deep Learning</h4>
        <p class="small-muted">
        Custom Convolutional Neural Network (CNN) and
        MobileNetV2 transfer learning.
        </p>
    </div>

    <div class="info-card">
        <h4>⚙️ Traditional Machine Learning</h4>
        <p class="small-muted">
        K-Nearest Neighbors, Support Vector Machine and
        Random Forest classifiers.
        </p>
    </div>

    <div class="info-card">
        <h4>🛠️ Technology Stack</h4>
        <p class="small-muted">
        Python • TensorFlow • Keras • Scikit-learn •
        NumPy • Streamlit • Pillow
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Supported Classes")

    for class_name in CLASS_NAMES:
        st.write("🍃", DISPLAY_NAMES[class_name])


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#91a99a; padding:15px;">
        🍅 <b style="color:#8ce0a7;">TomatoAI</b>
        <br>
        AI-Powered Tomato Leaf Disease Detection
        <br>
        <span style="font-size:12px;">
        Built with Python, TensorFlow and Streamlit
        </span>
    </div>
    """,
    unsafe_allow_html=True
)
