# Risk Dashboard

Interactive dashboard for visualizing credit risk model results including PD, LGD, EAD, and ECL.

## Features

- **Portfolio Overview**: Key metrics and ECL distribution
- **PD Analysis**: Default probability analysis by risk factors
- **LGD Analysis**: Loss given default analysis
- **EAD Analysis**: Exposure at default analysis
- **ECL Analysis**: Expected credit loss analysis
- **Model Monitoring**: Performance stability and drift analysis

## Requirements

- Streamlit
- Plotly
- Pandas
- NumPy

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the dashboard:

```bash
streamlit run risk_dashboard.py
```

The dashboard will be available at http://localhost:8501

## Components

1. **Sidebar Navigation**: Switch between different analysis types
2. **Key Metrics**: Portfolio-level statistics
3. **Visualizations**: Interactive charts and graphs
4. **Risk Analysis**: Detailed breakdown by risk factors
5. **Model Monitoring**: Stability and drift indicators

## Customization

To customize the dashboard:

1. Modify `risk_dashboard.py` to change visualizations
2. Update data sources in the `generate_sample_data()` function
3. Add new analysis tabs by extending the sidebar options
4. Customize styling with Streamlit components