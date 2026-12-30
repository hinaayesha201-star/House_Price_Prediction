
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d27, #151b43, #27144d);
    color: #f8fafc;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

.main-title {
    background: linear-gradient(120deg, #312e81, #2563eb, #7c3aed);
    padding: 32px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px #2563eb55;
    border: 1px solid #818cf8;
}

.main-title h1 {
    color: white !important;
    font-size: 38px;
    font-weight: 800;
}

.main-title p {
    color: #e0e7ff !important;
    font-size: 17px;
}

.stApp p, .stApp label, .stApp h1,
.stApp h2, .stApp h3, .stApp h4 {
    color: #f1f5f9;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1e3a8a, #312e81);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #818cf8;
    box-shadow: 0 5px 18px #00000044;
}

div[data-testid="stMetric"] label {
    color: #bfdbfe !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: white !important;
    font-weight: 800;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111936, #312e81);
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed) !important;
    color: white !important;
    border: 1px solid #818cf8 !important;
    border-radius: 12px !important;
    padding: 12px 22px !important;
    font-weight: 800 !important;
    min-height: 48px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #7c3aed, #db2777) !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #f1f5f9 !important;
    border: 1px solid #818cf8 !important;
    border-radius: 9px !important;
}

div[data-baseweb="select"] *,
div[data-baseweb="input"] input {
    color: #172554 !important;
}

div[data-testid="stForm"] {
    background: #172554;
    padding: 20px;
    border: 1px solid #6366f1;
    border-radius: 16px;
}

hr {
    border-color: #6366f1 !important;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    return joblib.load(BASE_DIR / "house_price_models.pkl")

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "train.csv.csv")

try:
    models = load_models()
    df = load_data()
except Exception as e:
    st.error(f"File Loading Error: {e}")
    st.stop()

X = df.drop(columns=["Id", "SalePrice"])

st.sidebar.title("🏡 House Price AI")
st.sidebar.write("Machine Learning Regression Project")
st.sidebar.info("Enter house details and predict its price.")

st.markdown("""
<div class="main-title">
<h1>🏡 House Price Prediction</h1>
<p>Intelligent House Price Estimation Using Machine Learning</p>
</div>
""", unsafe_allow_html=True)

st.write("Enter property details to estimate the house sale price.")

c1, c2, c3 = st.columns(3)
c1.metric("Total Properties", f"{len(df):,}")
c2.metric("Available Features", X.shape[1])
c3.metric("Trained Algorithms", len(models))

st.divider()
st.subheader("🧠 Select Machine Learning Algorithm")

selected_model = st.selectbox(
    "Choose Prediction Model",
    list(models.keys())
)

st.subheader("🏠 Enter House Details")

user_input = {}

with st.form("house_prediction_form"):
    columns = st.columns(3)

    for i, column in enumerate(X.columns):
        with columns[i % 3]:
            if pd.api.types.is_numeric_dtype(X[column]):
                value = X[column].median()
                if pd.isna(value):
                    value = 0
                user_input[column] = st.number_input(
                    column, value=float(value)
                )
            else:
                options = X[column].dropna().unique().tolist()
                if not options:
                    options = ["Unknown"]

                mode = X[column].mode()
                default = mode.iloc[0] if not mode.empty else options[0]
                index = options.index(default) if default in options else 0

                user_input[column] = st.selectbox(
                    column, options, index=index
                )

    predict = st.form_submit_button("🚀 Predict House Price")

if predict:
    input_df = pd.DataFrame([user_input])
    model = models[selected_model]
    prediction = model.predict(input_df)[0]

    st.divider()
    st.subheader("📊 Prediction Results")
    st.metric("Estimated House Price", f"${prediction:,.2f}")
    st.success("Prediction completed successfully!")

    average_price = df["SalePrice"].mean()

    chart_data = pd.DataFrame({
        "Price Type": ["Predicted Price", "Dataset Average"],
        
        "House Price": [prediction, average_price]
    })

    st.subheader("📈 Predicted Price vs Dataset Average")
    st.bar_chart(
        chart_data,
        x="Price Type",
        y="House Price"
    )

st.markdown("---")

st.markdown("""
<div style="
    background: linear-gradient(120deg, #312e81, #2563eb, #7c3aed);
    padding: 25px;
    border-radius: 15px;
    color: white;
    text-align: center;
">
    <h2 style="color:white;">📘 About This Project</h2>
    <p>House Price Prediction using Supervised Machine Learning</p>
</div>
""", unsafe_allow_html=True)

st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Best Model", "Random Forest")

with col2:
    st.metric("R² Score", "0.8946 (89.46%)")
st.subheader("📈 Model Evaluation Metrics")

results_df = pd.DataFrame({
    "Algorithm": ["Linear Regression", "KNN Regressor", "Decision Tree Regressor", "Random Forest Regressor"],
    "MAE": [18287.698623, 22604.310959, 26476.688356, 17408.137192],
    "MSE": [8.687092e+08, 1.499188e+09, 1.697039e+09, 8.083850e+08],
    "RMSE": [29473.873055, 38719.352954, 41195.137254, 28432.111903],
    "R² Score": [0.886744, 0.804547, 0.778753, 0.894609]
})

st.dataframe(
    results_df.style.format({
        "MAE": "{:,.2f}",
        "MSE": "{:,.2f}",
        "RMSE": "{:,.2f}",
        "R² Score": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.subheader("📊 Model Comparison")
st.bar_chart(results_df.set_index("Algorithm")[["R² Score"]])
st.subheader("✨ Project Features")

st.markdown("""
- Four Regression Algorithms
- Interactive House Features
- Automated House Price Prediction
- Model Comparison
- Random Forest as Best Performing Model
""")

st.subheader("🛠️ Technologies Used")
st.write("Python | Pandas | NumPy | Scikit-learn | Streamlit")

st.divider()
st.caption("Developed as an AI & Data Science Machine Learning Project")

