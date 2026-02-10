import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import plotly.express as px
import plotly.graph_objects as go

# Set page config
st.set_page_config(page_title="Hierarchical Clustering App", layout="wide")
st.title("🎯 Hierarchical Clustering & Classification")

# Sidebar
st.sidebar.header("Configuration")

# File upload or use default
uploaded_file = st.sidebar.file_uploader("Upload CSV file (optional)", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv('Mall_Customers (3).csv')
        st.sidebar.info("Using default Mall_Customers dataset")
    except FileNotFoundError:
        st.error("Please upload a CSV file or ensure Mall_Customers (3).csv is available")
        st.stop()

# Data preprocessing
st.header("📊 Data Overview")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Dataset Shape")
    st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
with col2:
    st.subheader("Columns to Drop")
    columns_to_drop = st.multiselect(
        "Select columns to drop",
        df.columns.tolist(),
        default=['CustomerID', 'Gender'] if 'CustomerID' in df.columns else []
    )

if st.button("Preview Data"):
    st.subheader("First 5 rows")
    st.dataframe(df.head())
    st.subheader("Data Types")
    st.dataframe(df.dtypes)

# Drop selected columns
df_processed = df.drop(columns=columns_to_drop)

# Standardize data
st.header("🔧 Data Standardization")
scaler = StandardScaler()
scaled_data_array = scaler.fit_transform(df_processed)
scaled_data = pd.DataFrame(scaled_data_array, columns=df_processed.columns)

st.success("✓ Data standardized successfully")
st.dataframe(scaled_data.head())

# Dendrogram
st.header("🌳 Dendrogram Analysis")
st.subheader("Hierarchical Clustering Dendrogram")

col1, col2 = st.columns(2)
with col1:
    linkage_method = st.selectbox(
        "Select linkage method",
        ['ward', 'complete', 'average', 'single'],
        help="Different methods for calculating distances between clusters"
    )

fig, ax = plt.subplots(figsize=(12, 6))
linked = linkage(scaled_data, method=linkage_method)
dendrogram(linked, orientation='top', distance_sort='descending', 
           show_leaf_counts=True, ax=ax)
ax.set_title(f'Dendrogram ({linkage_method} linkage)', fontsize=14, fontweight='bold')
ax.set_xlabel('Samples', fontsize=12)
ax.set_ylabel('Distances', fontsize=12)
st.pyplot(fig)

# Clustering
st.header("🎨 Hierarchical Clustering")
n_clusters = st.sidebar.slider(
    "Number of clusters",
    min_value=2,
    max_value=10,
    value=5,
    help="Choose the number of clusters for the Agglomerative Clustering"
)

model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
clusters = model.fit_predict(scaled_data)
scaled_data['Cluster'] = clusters

st.success(f"✓ Data clustered into {n_clusters} clusters")
st.write(f"Cluster distribution:\n{scaled_data['Cluster'].value_counts().sort_index()}")

# Visualization
st.subheader("Cluster Visualization")
col1, col2 = st.columns(2)

# Get numeric columns for visualization
numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()

with col1:
    if len(numeric_cols) >= 2:
        x_col = st.selectbox("X-axis", numeric_cols, key="x_axis")
        y_col = st.selectbox("Y-axis", numeric_cols, index=1 if len(numeric_cols) > 1 else 0, key="y_axis")
        
        fig_scatter = px.scatter(
            scaled_data,
            x=x_col,
            y=y_col,
            color='Cluster',
            title=f'Hierarchical Clustering: {x_col} vs {y_col}',
            color_continuous_scale='Rainbow',
            size_max=10
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

with col2:
    if len(numeric_cols) >= 2:
        fig_scatter2 = px.scatter_3d(
            scaled_data,
            x=numeric_cols[0],
            y=numeric_cols[1],
            z=numeric_cols[2] if len(numeric_cols) > 2 else numeric_cols[0],
            color='Cluster',
            title='3D Cluster Visualization',
            color_continuous_scale='Rainbow'
        )
        st.plotly_chart(fig_scatter2, use_container_width=True)

# Classification Model
st.header("🤖 Decision Tree Classification")
st.write("Training a Decision Tree Classifier on the clustered data...")

X = scaled_data.drop('Cluster', axis=1)
y = scaled_data['Cluster']

test_size = st.sidebar.slider(
    "Test set size",
    min_value=0.1,
    max_value=0.5,
    value=0.2,
    step=0.05,
    help="Proportion of data to use for testing"
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
y_pred = dt_model.predict(X_test)

# Model Performance
col1, col2, col3 = st.columns(3)

accuracy = accuracy_score(y_test, y_pred)
with col1:
    st.metric("Accuracy Score", f"{accuracy:.4f}", f"{accuracy*100:.2f}%")

with col2:
    st.metric("Training Set Size", f"{len(X_train)} samples")

with col3:
    st.metric("Test Set Size", f"{len(X_test)} samples")

# Classification Report
st.subheader("Classification Report")
report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df.round(4))

# Confusion Matrix
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm, 
            xticklabels=range(n_clusters), yticklabels=range(n_clusters))
ax_cm.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax_cm.set_ylabel('True Label', fontsize=12)
ax_cm.set_xlabel('Predicted Label', fontsize=12)
st.pyplot(fig_cm)

# Download Options
st.header("💾 Download Results")
col1, col2, col3 = st.columns(3)

with col1:
    csv = scaled_data.to_csv(index=False)
    st.download_button(
        label="Download Clustered Data (CSV)",
        data=csv,
        file_name="clustered_data.csv",
        mime="text/csv"
    )

with col2:
    # Save model to bytes
    model_bytes = pickle.dumps(dt_model)
    st.download_button(
        label="Download Decision Tree Model",
        data=model_bytes,
        file_name="decision_tree_model.pkl",
        mime="application/octet-stream"
    )

with col3:
    # Save scaler to bytes
    scaler_bytes = pickle.dumps(scaler)
    st.download_button(
        label="Download Scaler",
        data=scaler_bytes,
        file_name="scaler.pkl",
        mime="application/octet-stream"
    )

# Footer
st.divider()
st.markdown("""
---
**About this app:**
- Uses Hierarchical Agglomerative Clustering for unsupervised learning
- Trains a Decision Tree Classifier to predict cluster assignments
- Supports customizable number of clusters and linkage methods
- Interactive visualizations with Plotly
""")
