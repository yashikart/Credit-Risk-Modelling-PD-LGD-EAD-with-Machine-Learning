"""
Streamlit Risk Dashboard for Credit Risk Modeling
Interactive dashboard for visualizing PD, LGD, EAD, and ECL results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page config
st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("Credit Risk Modeling Dashboard")
st.markdown("""
This dashboard visualizes the results of credit risk models including:
- **Probability of Default (PD)**
- **Loss Given Default (LGD)**
- **Exposure at Default (EAD)**
- **Expected Credit Loss (ECL)**
""")

# Sidebar
st.sidebar.header("Dashboard Controls")
analysis_type = st.sidebar.selectbox(
    "Select Analysis Type",
    ["Overview", "PD Analysis", "LGD Analysis", "EAD Analysis", "ECL Analysis", "Model Monitoring"]
)

# Generate synthetic data for demonstration
@st.cache_data
def generate_sample_data():
    """Generate sample data for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    # Create sample data
    data = pd.DataFrame({
        'loan_id': range(1, n_samples + 1),
        'credit_score_bin': np.random.choice(['Poor', 'Fair', 'Good', 'Very_Good', 'Excellent'], n_samples),
        'dti_bucket': np.random.choice(['Low', 'Moderate', 'High', 'Very_High'], n_samples),
        'ltv_category': np.random.choice(['Low', 'Moderate', 'High', 'Very_High'], n_samples),
        'loan_term_category': np.random.choice(['Short', 'Standard', 'Extended'], n_samples),
        'season': np.random.choice(['Winter', 'Spring', 'Summer', 'Fall'], n_samples),
        'economic_condition': np.random.choice(['Recession', 'Growth'], n_samples),
        'year': np.random.choice([2023, 2024], n_samples),
        'quarter': np.random.choice(['Q1', 'Q2', 'Q3', 'Q4'], n_samples)
    })
    
    # Create risk-based synthetic targets
    # PD (default probability)
    risk_score = (
        (data['dti_bucket'].map({'Low': 0, 'Moderate': 1, 'High': 2, 'Very_High': 3})) +
        (data['ltv_category'].map({'Low': 0, 'Moderate': 1, 'High': 2, 'Very_High': 3})) +
        (data['credit_score_bin'].map({'Poor': 4, 'Fair': 3, 'Good': 2, 'Very_Good': 1, 'Excellent': 0}))
    )
    risk_normalized = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())
    data['pd'] = np.clip(risk_normalized + np.random.normal(0, 0.1, n_samples), 0.001, 0.999)
    
    # LGD (loss given default)
    loss_score = (
        (data['ltv_category'].map({'Low': 0, 'Moderate': 1, 'High': 2, 'Very_High': 3})) +
        (data['dti_bucket'].map({'Low': 0, 'Moderate': 1, 'High': 2, 'Very_High': 3})) +
        (data['credit_score_bin'].map({'Poor': 4, 'Fair': 3, 'Good': 2, 'Very_Good': 1, 'Excellent': 0}))
    )
    loss_normalized = (loss_score - loss_score.min()) / (loss_score.max() - loss_score.min())
    data['lgd'] = np.clip(loss_normalized + np.random.normal(0, 0.1, n_samples), 0, 1)
    
    # EAD (exposure at default)
    data['ead'] = np.clip(
        200000 * (1 + loss_normalized * 0.2 + np.random.normal(0, 0.1, n_samples)), 
        10000, 1000000
    )
    
    # ECL (expected credit loss)
    data['ecl'] = data['pd'] * data['lgd'] * data['ead']
    
    return data

# Load data
data = generate_sample_data()

# Main dashboard content
if analysis_type == "Overview":
    st.header("Portfolio Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Loans", f"{len(data):,}")
    
    with col2:
        st.metric("Average PD", f"{data['pd'].mean():.2%}")
    
    with col3:
        st.metric("Average LGD", f"{data['lgd'].mean():.2%}")
    
    with col4:
        st.metric("Total ECL", f"${data['ecl'].sum()/1e6:.1f}M")
    
    # ECL by risk factors
    st.subheader("ECL Distribution by Risk Factors")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.box(data, x='credit_score_bin', y='ecl', 
                     title='ECL by Credit Score',
                     labels={'credit_score_bin': 'Credit Score', 'ecl': 'ECL ($)'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.box(data, x='ltv_category', y='ecl', 
                     title='ECL by LTV Category',
                     labels={'ltv_category': 'LTV Category', 'ecl': 'ECL ($)'})
        st.plotly_chart(fig, use_container_width=True)
    
    # ECL trend over time
    st.subheader("ECL Trend Analysis")
    yearly_ecl = data.groupby('year')['ecl'].sum().reset_index()
    fig = px.line(yearly_ecl, x='year', y='ecl', 
                  title='Total ECL by Year',
                  labels={'year': 'Year', 'ecl': 'Total ECL ($)'})
    st.plotly_chart(fig, use_container_width=True)

elif analysis_type == "PD Analysis":
    st.header("Probability of Default (PD) Analysis")
    
    # PD distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(data, x='pd', nbins=50, 
                          title='PD Distribution',
                          labels={'pd': 'Probability of Default'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.box(data, x='credit_score_bin', y='pd', 
                     title='PD by Credit Score',
                     labels={'credit_score_bin': 'Credit Score', 'pd': 'PD'})
        st.plotly_chart(fig, use_container_width=True)
    
    # PD by multiple factors
    st.subheader("PD Analysis by Risk Factors")
    factor_cols = st.columns(3)
    
    with factor_cols[0]:
        fig = px.box(data, x='dti_bucket', y='pd', 
                     title='PD by DTI Bucket')
        st.plotly_chart(fig, use_container_width=True)
    
    with factor_cols[1]:
        fig = px.box(data, x='ltv_category', y='pd', 
                     title='PD by LTV Category')
        st.plotly_chart(fig, use_container_width=True)
    
    with factor_cols[2]:
        fig = px.box(data, x='loan_term_category', y='pd', 
                     title='PD by Loan Term')
        st.plotly_chart(fig, use_container_width=True)

elif analysis_type == "LGD Analysis":
    st.header("Loss Given Default (LGD) Analysis")
    
    # LGD distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(data, x='lgd', nbins=50, 
                          title='LGD Distribution',
                          labels={'lgd': 'Loss Given Default'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.box(data, x='credit_score_bin', y='lgd', 
                     title='LGD by Credit Score',
                     labels={'credit_score_bin': 'Credit Score', 'lgd': 'LGD'})
        st.plotly_chart(fig, use_container_width=True)
    
    # LGD by risk factors
    st.subheader("LGD Analysis by Risk Factors")
    factor_cols = st.columns(3)
    
    with factor_cols[0]:
        fig = px.box(data, x='dti_bucket', y='lgd', 
                     title='LGD by DTI Bucket')
        st.plotly_chart(fig, use_container_width=True)
    
    with factor_cols[1]:
        fig = px.box(data, x='ltv_category', y='lgd', 
                     title='LGD by LTV Category')
        st.plotly_chart(fig, use_container_width=True)
    
    with factor_cols[2]:
        fig = px.box(data, x='economic_condition', y='lgd', 
                     title='LGD by Economic Condition')
        st.plotly_chart(fig, use_container_width=True)

elif analysis_type == "EAD Analysis":
    st.header("Exposure at Default (EAD) Analysis")
    
    # EAD distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(data, x='ead', nbins=50, 
                          title='EAD Distribution',
                          labels={'ead': 'Exposure at Default ($)'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.box(data, x='credit_score_bin', y='ead', 
                     title='EAD by Credit Score',
                     labels={'credit_score_bin': 'Credit Score', 'ead': 'EAD ($)'})
        st.plotly_chart(fig, use_container_width=True)
    
    # EAD by risk factors
    st.subheader("EAD Analysis by Risk Factors")
    factor_cols = st.columns(3)
    
    with factor_cols[0]:
        fig = px.box(data, x='dti_bucket', y='ead', 
                     title='EAD by DTI Bucket')
        st.plotly_chart(fig, use_container_width=True)
    
    with factor_cols[1]:
        fig = px.box(data, x='ltv_category', y='ead', 
                     title='EAD by LTV Category')
        st.plotly_chart(fig, use_container_width=True)
    
    with factor_cols[2]:
        fig = px.box(data, x='loan_term_category', y='ead', 
                     title='EAD by Loan Term')
        st.plotly_chart(fig, use_container_width=True)

elif analysis_type == "ECL Analysis":
    st.header("Expected Credit Loss (ECL) Analysis")
    
    # ECL distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(data, x='ecl', nbins=50, 
                          title='ECL Distribution',
                          labels={'ecl': 'Expected Credit Loss ($)'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Top 10 loans by ECL
        top_ecl = data.nlargest(10, 'ecl')
        fig = px.bar(top_ecl, x='loan_id', y='ecl', 
                     title='Top 10 Loans by ECL',
                     labels={'loan_id': 'Loan ID', 'ecl': 'ECL ($)'})
        st.plotly_chart(fig, use_container_width=True)
    
    # ECL by segments
    st.subheader("ECL by Portfolio Segments")
    segment_cols = st.columns(2)
    
    with segment_cols[0]:
        segment_ecl = data.groupby('credit_score_bin')['ecl'].sum().reset_index()
        fig = px.bar(segment_ecl, x='credit_score_bin', y='ecl', 
                     title='Total ECL by Credit Score',
                     labels={'credit_score_bin': 'Credit Score', 'ecl': 'Total ECL ($)'})
        st.plotly_chart(fig, use_container_width=True)
    
    with segment_cols[1]:
        segment_ecl = data.groupby('ltv_category')['ecl'].sum().reset_index()
        fig = px.bar(segment_ecl, x='ltv_category', y='ecl', 
                     title='Total ECL by LTV Category',
                     labels={'ltv_category': 'LTV Category', 'ecl': 'Total ECL ($)'})
        st.plotly_chart(fig, use_container_width=True)

elif analysis_type == "Model Monitoring":
    st.header("Model Performance Monitoring")
    
    # Simulate model performance over time
    np.random.seed(42)
    months = pd.date_range('2023-01-01', '2024-12-01', freq='M')
    performance_data = pd.DataFrame({
        'month': months,
        'pd_stability': np.random.normal(0.15, 0.02, len(months)) + np.linspace(0, 0.01, len(months)),
        'lgd_stability': np.random.normal(0.45, 0.03, len(months)) + np.linspace(0, -0.02, len(months)),
        'ead_stability': np.random.normal(0.65, 0.04, len(months)) + np.linspace(0, 0.015, len(months))
    })
    
    # Performance stability chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=performance_data['month'], y=performance_data['pd_stability'],
                            mode='lines+markers', name='PD Stability'))
    fig.add_trace(go.Scatter(x=performance_data['month'], y=performance_data['lgd_stability'],
                            mode='lines+markers', name='LGD Stability'))
    fig.add_trace(go.Scatter(x=performance_data['month'], y=performance_data['ead_stability'],
                            mode='lines+markers', name='EAD Stability'))
    
    fig.update_layout(title='Model Stability Over Time',
                      xaxis_title='Month',
                      yaxis_title='Stability Index')
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Drift analysis
    st.subheader("Model Drift Analysis")
    drift_data = pd.DataFrame({
        'Metric': ['Population Stability Index', 'Characteristic Stability Index', 'Model Score Stability'],
        'Value': [0.08, 0.12, 0.05],
        'Threshold': [0.1, 0.1, 0.1],
        'Status': ['Stable', 'Drift Detected', 'Stable']
    })
    
    # Color code based on status
    def color_status(val):
        if val == 'Stable':
            return 'background-color: green'
        else:
            return 'background-color: orange'
    
    st.dataframe(drift_data.style.applymap(color_status, subset=['Status']))

# Footer
st.markdown("---")
st.markdown("📊 Credit Risk Modeling Dashboard | Data refreshed daily | Last updated: Today")

if __name__ == "__main__":
    pass