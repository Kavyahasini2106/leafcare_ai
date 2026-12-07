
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

st.markdown("""
<style>
.stApp {
    background: #f4f8f3;
}
h1, h2, h3 {
    color: #1b5e35;
}
[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce9dc;
}
.stButton button {
    background: #23834a;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
}
</style>
""", unsafe_allow_html=True)

st.title("🌿 LeafCare AI")
st.caption("AI-powered plant disease screening and analysis")
st.divider()

st.subheader("🌱 Plant Information")

col1, col2 = st.columns(2)

with col1:
    crop = st.selectbox(
        "Select Crop",
        ["Tomato", "Potato", "Pepper"]
    )

with col2:
    soil = st.selectbox(
        "Select Soil Type",
        ["Loamy", "Clay", "Sandy", "Silty", "Other"]
    )

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf", width=350)

if st.button("🔍 Analyse Leaf", use_container_width=True):
    if uploaded_file is None:
        st.warning("Please upload a leaf image first.")
    else:
        with st.spinner("Our AI agents are analysing your leaf..."):
            try:
                image = Image.open(uploaded_file).convert("RGB")

                model = PlantDiseaseModel(
                    image=image,
                    crop=crop,
                    soil=soil
                )

                report = model.run_analysis()

                st.success("Analysis completed!")

                st.subheader("📊 Analysis Results")

                c1, c2 = st.columns(2)

                with c1:
                    st.metric("Predicted Disease", report["Disease"])

                with c2:
                    st.metric(
                        "Confidence",
                        report["Confidence"]
                    )

                st.subheader("Top 3 Predictions")

                predictions = pd.DataFrame(
                    report["Top 3 Predictions"]
                )

                fig = px.bar(
                    predictions,
                    x="confidence",
                    y="disease",
                    orientation="h",
                    color="confidence",
                    title="Prediction Confidence"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.subheader("🩺 Screening Assessment")
                st.write(report["Screening Assessment"])
                st.write(report["Diagnosis"])

                st.subheader("🌾 Fertilizer Guidance")
                st.info(report["Fertilizer Recommendation"])

                st.subheader("🤖 Five-Agent Report")
                st.json(report)

            except Exception as e:
                st.error(f"Analysis error: {e}")

st.divider()
st.caption("LeafCare AI | Academic Project")
