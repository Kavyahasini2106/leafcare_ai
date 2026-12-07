
import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from agents import PlantDiseaseModel

st.set_page_config(
    page_title="LeafCare AI",
    page_icon="🌿",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f8f4;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background: #eaf3e9;
    border-right: 1px solid #dce9dc;
}

[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #e2ebe0;
    box-shadow: 0 3px 12px rgba(25,70,35,0.04);
}

[data-testid="stMetricLabel"] {
    color: #66816a;
}

[data-testid="stMetricValue"] {
    color: #205c35;
    font-weight: 800;
}

.stButton button {
    background: #237b43;
    color: white;
    border: none;
    border-radius: 10px;
    height: 3rem;
    font-weight: 700;
    width: 100%;
}

.stButton button:hover {
    background: #185d32;
    color: white;
    border: none;
}

h1, h2, h3 {
    color: #204f30;
}

.hero {
    background: linear-gradient(120deg, #174e2d, #32834b);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 5px;
}

.hero p {
    color: #e1f0e2;
    font-size: 16px;
}

.section-title {
    color: #245a35;
    font-size: 22px;
    font-weight: 800;
    margin: 20px 0 12px 0;
}

.result-card {
    background: white;
    border: 1px solid #e1ebe0;
    border-radius: 16px;
    padding: 22px;
    margin: 8px 0;
    box-shadow: 0 4px 15px rgba(30,70,35,0.04);
}

.result-label {
    color: #718574;
    font-size: 13px;
    font-weight: 600;
}

.result-value {
    color: #205b35;
    font-size: 22px;
    font-weight: 800;
    margin-top: 8px;
}

.footer {
    text-align: center;
    color: #829183;
    padding: 25px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🌿 LeafCare AI")
    st.caption("Intelligent Plant Health Assistant")

    st.divider()

    st.markdown("### 🌱 Plant Details")

    crop = st.selectbox(
        "Select Crop",
        ["Tomato", "Potato", "Pepper"]
    )

    soil = st.selectbox(
        "Soil Type",
        ["Loamy", "Clay", "Sandy", "Silty", "Other"]
    )

    st.divider()

    st.markdown("### 🤖 AI System")
    st.success("CNN Model Ready")
    st.success("5 Agents Configured")

    st.divider()

    st.caption("LeafCare AI | Academic Project")


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🌿 LeafCare AI</h1>
    <p>Smart plant disease screening powered by Deep Learning
    and Multi-Agent Intelligence.</p>
    <span style="background:#ffffff25;padding:7px 13px;
    border-radius:20px;font-size:12px;">
    ✦ AI Powered Plant Health Analysis
    </span>
</div>
""", unsafe_allow_html=True)


# ---------------- IMAGE UPLOAD ----------------

st.markdown('<div class="section-title">📸 Plant Image Analysis</div>',
            unsafe_allow_html=True)

left, right = st.columns([1.15, 1])

with left:
    uploaded_file = st.file_uploader(
        "Upload a clear leaf image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG or PNG image of a plant leaf."
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Leaf Image",
                 use_container_width=True)
    else:
        st.info("Upload a leaf image to begin your analysis.")

with right:
    st.markdown("### 🌱 Analysis Information")

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">SELECTED CROP</div>
        <div class="result-value">{crop}</div>
    </div>
    <div class="result-card">
        <div class="result-label">SOIL TYPE</div>
        <div class="result-value">{soil}</div>
    </div>
    <div class="result-card">
        <div class="result-label">ANALYSIS ENGINE</div>
        <div class="result-value">CNN + 5 AI Agents</div>
    </div>
    """, unsafe_allow_html=True)

    analyse = st.button(
        "🔍  Analyse Plant Health",
        use_container_width=True
    )


# ---------------- ANALYSIS ----------------

if analyse:

    if uploaded_file is None:
        st.warning("Please upload a leaf image first.")

    else:
        with st.spinner("🌿 AI agents are analysing your leaf..."):

            try:
                image = Image.open(uploaded_file).convert("RGB")

                plant_model = PlantDiseaseModel(
                    image=image,
                    crop=crop,
                    soil=soil
                )

                report = plant_model.run_analysis()

                st.session_state["leafcare_report"] = report

            except Exception as error:
                st.error(f"Analysis failed: {error}")


# ---------------- RESULTS ----------------

if "leafcare_report" in st.session_state:

    report = st.session_state["leafcare_report"]

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Disease Detection Results</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("🌿 Predicted Disease", report["Disease"])

    with c2:
        st.metric("🎯 Model Confidence", report["Confidence"])

    with c3:
        st.metric("🩺 Assessment", report["Screening Assessment"])

    # Diagnosis

    st.markdown("### 🩺 AI Diagnosis")

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">SCREENING RESULT</div>
        <div class="result-value">{report["Screening Assessment"]}</div>
        <p>{report["Diagnosis"]}</p>
    </div>
    """, unsafe_allow_html=True)

    # Prediction chart

    st.markdown("### 📈 Top 3 Predictions")

    predictions = pd.DataFrame(report["Top 3 Predictions"])

    fig = px.bar(
        predictions,
        x="confidence",
        y="disease",
        orientation="h",
        text="confidence",
        color="confidence",
        color_continuous_scale=["#b5d9b8", "#237b43"]
    )

    fig.update_layout(
        height=320,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Confidence (%)",
        yaxis_title="",
        showlegend=False,
        margin=dict(l=10, r=20, t=20, b=20)
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Recommendations

    st.markdown("### 🌾 Plant Care Recommendations")

    st.info(report["Fertilizer Recommendation"])

    # Agent workflow

    st.markdown("### 🤖 Five-Agent Workflow")

    agent_names = [
        ("01", "Input Agent", "Processes uploaded leaf image"),
        ("02", "Disease Detection Agent", "Predicts possible diseases"),
        ("03", "Diagnosis Agent", "Provides screening assessment"),
        ("04", "Fertilizer Agent", "Provides general nutrition guidance"),
        ("05", "Coordinator Agent", "Combines the analysis report")
    ]

    for number, name, description in agent_names:
        st.markdown(f"""
        <div class="result-card">
            <span style="color:#27834a;font-weight:800;">
            {number} &nbsp; ✓
            </span>
            <b style="color:#205b35;">{name}</b>
            <p style="color:#748575;margin:5px 0 0 35px;">
            {description}
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Report download

    st.markdown("### 📄 Download Analysis")

    csv_data = predictions.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Prediction Results",
        data=csv_data,
        file_name="leafcare_predictions.csv",
        mime="text/csv"
    )

    with st.expander("View Complete AI Report"):
        st.json(report)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    🌿 LeafCare AI · Intelligent Plant Health Screening
    <br>Developed as an Academic Project
</div>
""", unsafe_allow_html=True)
