import streamlit as st
import pandas as pd
import plotly.express as px

# Try importing sklearn safely
try:
    from sklearn.cluster import KMeans
    sklearn_available = True
except:
    sklearn_available = False

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🧑‍🤝‍🧑",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

h1, h2, h3 {
    color: white;
}

div[data-testid="metric-container"] {
    background-color: #1e293b;
    padding: 15px;
    border-radius: 15px;
    border: 1px solid #334155;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🧑‍🤝‍🧑 Customer Segmentation Dashboard")
st.markdown("### Customer Analytics & Segmentation Project")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("customer_data.csv")

# ---------------- SIDEBAR FILTERS ----------------
st.sidebar.title("🎛 Dashboard Filters")

gender_filter = st.sidebar.selectbox(
    "Select Gender",
    ["All"] + list(df["Gender"].unique())
)

# ---------------- FILTER DATA ----------------
filtered_df = df.copy()

if gender_filter != "All":
    filtered_df = filtered_df[
        filtered_df["Gender"] == gender_filter
    ]

# ---------------- EMPTY CHECK ----------------
if filtered_df.empty:
    st.warning("⚠ No matching data found.")
    filtered_df = df.copy()

# ---------------- MACHINE LEARNING ----------------
if sklearn_available:

    X = filtered_df[["AnnualIncome", "SpendingScore"]]

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    filtered_df["Cluster"] = kmeans.fit_predict(X)

else:
    st.error("⚠ scikit-learn library not installed.")
    st.info("Run this command in terminal:")
    st.code("py -m pip install scikit-learn")

    # Dummy cluster values
    filtered_df["Cluster"] = 0

# ---------------- KPI SECTION ----------------
st.subheader("📌 Key Insights")

total_customers = len(filtered_df)
avg_income = filtered_df["AnnualIncome"].mean()
avg_score = filtered_df["SpendingScore"].mean()

col1, col2, col3 = st.columns(3)

col1.metric(
    "👥 Total Customers",
    total_customers
)

col2.metric(
    "💰 Avg Income",
    f"${avg_income:.0f}k"
)

col3.metric(
    "🛍 Avg Spending Score",
    f"{avg_score:.0f}"
)

st.markdown("---")

# ---------------- SCATTER PLOT ----------------
st.subheader("📊 Customer Segments")

fig1 = px.scatter(
    filtered_df,
    x="AnnualIncome",
    y="SpendingScore",
    color="Cluster",
    size="Age",
    hover_data=["CustomerID"],
    template="plotly_dark"
)

st.plotly_chart(fig1, use_container_width=True)

# ---------------- BAR CHART ----------------
st.subheader("📈 Average Spending by Cluster")

cluster_avg = (
    filtered_df.groupby("Cluster", as_index=False)["SpendingScore"]
    .mean()
)

fig2 = px.bar(
    cluster_avg,
    x="Cluster",
    y="SpendingScore",
    color="Cluster",
    text_auto=True,
    template="plotly_dark"
)

st.plotly_chart(fig2, use_container_width=True)

# ---------------- PIE CHART ----------------
st.subheader("🥧 Gender Distribution")

fig3 = px.pie(
    filtered_df,
    names="Gender",
    template="plotly_dark"
)

st.plotly_chart(fig3, use_container_width=True)

# ---------------- HISTOGRAM ----------------
st.subheader("📊 Income Distribution")

fig4 = px.histogram(
    filtered_df,
    x="AnnualIncome",
    nbins=10,
    color="Gender",
    template="plotly_dark"
)

st.plotly_chart(fig4, use_container_width=True)

# ---------------- DATA TABLE ----------------
st.subheader("📋 Customer Data")

st.dataframe(
    filtered_df,
    use_container_width=True
)

# ---------------- DOWNLOAD BUTTON ----------------
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇ Download Segmented Data",
    data=csv,
    file_name="customer_segments.csv",
    mime="text/csv"
)

# ---------------- SUMMARY ----------------
st.subheader("📑 Dashboard Summary")

st.success(f"""
Total Customers: {total_customers}

Average Income: ${avg_income:.0f}k

Average Spending Score: {avg_score:.0f}
""")

