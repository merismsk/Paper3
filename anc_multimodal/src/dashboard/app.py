"""Streamlit dashboard for Multi-Modal ANC experiment visualization."""
import os
import sys
import json
import glob
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px


st.set_page_config(page_title="Multi-Modal ANC Dashboard", layout="wide")
st.title("Multi-Modal ANC Simulation Results")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs')


def load_results(experiment_name: str) -> dict:
    """Load results JSON for an experiment."""
    path = os.path.join(OUTPUT_DIR, experiment_name, f'{experiment_name}_results.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# Sidebar
st.sidebar.header("Experiment Selection")
experiments = ['baseline', 'fusion', 'ablation']
selected_exp = st.sidebar.selectbox("Select Experiment", experiments)

# Load results
results = load_results(selected_exp)

if not results:
    st.warning(f"No results found for '{selected_exp}'. Run the experiment first:\n"
               f"`python main.py --experiment {selected_exp} --config configs/default.yaml`")
else:
    if selected_exp == 'fusion':
        st.header("Fusion Experiment Results")

        # NR comparison table
        st.subheader("Noise Reduction (dB)")
        scenarios = list(results.keys())
        methods = list(results[scenarios[0]].keys()) if scenarios else []

        if scenarios and methods:
            # Build table
            table_data = {"Method": methods}
            for sc in scenarios:
                table_data[sc] = [results[sc].get(m, {}).get('nr_db', 0) for m in methods]
            st.dataframe(table_data)

            # Bar chart
            fig = go.Figure()
            for method in methods:
                values = [results[sc].get(method, {}).get('nr_db', 0) for sc in scenarios]
                fig.add_trace(go.Bar(name=method, x=scenarios, y=values))
            fig.update_layout(barmode='group', title='Noise Reduction by Method and Scenario',
                              yaxis_title='NR (dB)')
            st.plotly_chart(fig, use_container_width=True)

    elif selected_exp == 'baseline':
        st.header("Baseline Experiment Results")
        scenarios = list(results.keys())
        if scenarios:
            table_data = {}
            for sc in scenarios:
                for method, metrics in results[sc].items():
                    table_data.setdefault('Method', []).append(f"{method} ({sc})")
                    table_data.setdefault('NR (dB)', []).append(metrics.get('nr_db', 0))
                    table_data.setdefault('Conv. Time (s)', []).append(
                        metrics.get('convergence_time', -1))
            st.dataframe(table_data)

    elif selected_exp == 'ablation':
        st.header("Ablation Study Results")
        for ablation_name, ablation_data in results.items():
            st.subheader(f"Ablation: {ablation_name}")
            if ablation_data:
                st.json(ablation_data)

# Show figures
st.sidebar.header("Figures")
fig_dir = os.path.join(OUTPUT_DIR, selected_exp, 'figures')
if os.path.exists(fig_dir):
    figures = sorted(glob.glob(os.path.join(fig_dir, '*.png')))
    if figures:
        selected_fig = st.sidebar.selectbox("Select Figure",
                                             [os.path.basename(f) for f in figures])
        fig_path = os.path.join(fig_dir, selected_fig)
        st.image(fig_path, caption=selected_fig, use_container_width=True)
    else:
        st.sidebar.info("No figures generated yet.")
else:
    st.sidebar.info("No figures directory found.")
