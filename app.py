"""
Operational Risk Monitoring Dashboard
======================================
Interactive web application built with Python and Streamlit
for operational risk monitoring and self-service data exploration.

Features:
- Real-time risk event monitoring and KPI tracking
- Interactive filters for self-service exploration
- Predictive modeling (classification & trend forecasting)
- Automated report generation for stakeholder distribution
- Data quality validation and lineage tracking
- Unified risk view from multiple data sources

Author: Ram Kumar
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

from config import (
    APP_TITLE, APP_ICON, APP_LAYOUT,
    RISK_THRESHOLDS, COLORS, SEVERITY_COLORS
)
from data_extraction import (
    extract_primary_risk_data, extract_external_risk_data,
    extract_from_uploaded_file, validate_data_quality,
    create_unified_risk_view
)
from model import train_risk_classifier, forecast_risk_trend
from report_generator import (
    generate_summary_report, get_report_as_csv
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=APP_LAYOUT,
    initial_sidebar_state="expanded"
)

# Load custom CSS
css_path = os.path.join('assets', 'barclays_style.css')
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_data():
    """Load and cache data from multiple sources."""
    try:
        risk_df = extract_primary_risk_data()
        external_df = extract_external_risk_data()
        unified_df = create_unified_risk_view(risk_df, external_df)
        return unified_df, external_df, None
    except FileNotFoundError as e:
        return None, None, str(e)


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title(f"{APP_ICON} {APP_TITLE}")
st.sidebar.markdown("---")

# Data Source Selection
data_source = st.sidebar.radio(
    "📁 Data Source",
    ["Built-in Dataset", "Upload Custom CSV"],
    index=0
)

if data_source == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Upload Risk Data (CSV)", type=['csv']
    )
    if uploaded_file:
        df, error = extract_from_uploaded_file(uploaded_file)
        if error:
            st.sidebar.error(f"Error: {error}")
            st.stop()
        external_df = None
    else:
        st.info("👈 Upload a CSV file to begin.")
        st.stop()
else:
    df, external_df, error = load_data()
    if error:
        st.error(f"Data not found. Run: `python data/generate_data.py`")
        st.stop()

# Navigation
page = st.sidebar.selectbox(
    "📊 Navigate",
    [
        "Executive Overview",
        "Risk Analysis",
        "Predictive Modeling",
        "Trend Forecasting",
        "Data Quality",
        "Report Generator"
    ]
)

st.sidebar.markdown("---")

# Global Filters
st.sidebar.subheader("🔍 Filters")
filters_applied = {}

if 'risk_category' in df.columns:
    selected_categories = st.sidebar.multiselect(
        "Risk Category",
        df['risk_category'].unique(),
        default=df['risk_category'].unique()
    )
    df = df[df['risk_category'].isin(selected_categories)]
    filters_applied['risk_category'] = selected_categories

if 'business_unit' in df.columns:
    selected_units = st.sidebar.multiselect(
        "Business Unit",
        df['business_unit'].unique(),
        default=df['business_unit'].unique()
    )
    df = df[df['business_unit'].isin(selected_units)]
    filters_applied['business_unit'] = selected_units

if 'severity' in df.columns:
    selected_severity = st.sidebar.multiselect(
        "Severity",
        df['severity'].unique(),
        default=df['severity'].unique()
    )
    df = df[df['severity'].isin(selected_severity)]
    filters_applied['severity'] = selected_severity

if 'region' in df.columns:
    selected_regions = st.sidebar.multiselect(
        "Region",
        df['region'].unique(),
        default=df['region'].unique()
    )
    df = df[df['region'].isin(selected_regions)]
    filters_applied['region'] = selected_regions

if 'event_date' in df.columns:
    min_date = df['event_date'].min().date()
    max_date = df['event_date'].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    if len(date_range) == 2:
        df = df[
            (df['event_date'].dt.date >= date_range[0]) &
            (df['event_date'].dt.date <= date_range[1])
        ]
        filters_applied['date_range'] = f"{date_range[0]} to {date_range[1]}"

st.sidebar.markdown("---")
st.sidebar.caption(
    "Built by Ram Kumar | "
    "[GitHub](https://github.com/ramkumar) | "
    "[LinkedIn](https://linkedin.com/in/ramkumar)"
)


# ============================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ============================================================
if page == "Executive Overview":
    st.title("📊 Executive Overview")
    st.markdown(
        "Real-time operational risk monitoring across business units and regions."
    )

    # KPI Metrics Row
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Total Events",
            f"{len(df):,}",
            delta=None
        )

    with col2:
        high_risk = len(
            df[df['risk_score'] >= RISK_THRESHOLDS['high']]
        ) if 'risk_score' in df.columns else 0
        st.metric(
            "High Risk Events",
            f"{high_risk:,}",
            delta=f"{(high_risk/len(df)*100):.1f}%" if len(df) > 0 else "0%"
        )

    with col3:
        avg_score = round(
            df['risk_score'].mean(), 1
        ) if 'risk_score' in df.columns else 0
        st.metric("Avg Risk Score", f"{avg_score}")

    with col4:
        total_loss = df[
            'net_loss_usd'
        ].sum() if 'net_loss_usd' in df.columns else 0
        if total_loss >= 1_000_000:
            loss_display = f"${total_loss/1_000_000:.1f}M"
        else:
            loss_display = f"${total_loss/1_000:,.0f}K"
        st.metric("Total Net Loss", loss_display)

    with col5:
        open_events = len(
            df[df['status'] == 'Open']
        ) if 'status' in df.columns else 0
        st.metric("Open Events", f"{open_events:,}")

    st.markdown("---")

    # Charts Row 1
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Risk Score Distribution")
        if 'risk_score' in df.columns:
            fig_dist = px.histogram(
                df, x='risk_score', nbins=40,
                color_discrete_sequence=[COLORS['primary']],
                labels={'risk_score': 'Risk Score', 'count': 'Frequency'}
            )
            fig_dist.add_vline(
                x=RISK_THRESHOLDS['high'],
                line_dash="dash", line_color=COLORS['danger'],
                annotation_text="High Risk Threshold"
            )
            fig_dist.update_layout(
                height=350, margin=dict(t=30, b=30),
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_dist, use_container_width=True)

    with col_right:
        st.subheader("Events by Severity")
        if 'severity' in df.columns:
            severity_counts = df['severity'].value_counts().reset_index()
            severity_counts.columns = ['Severity', 'Count']
            severity_order = ['Low', 'Medium', 'High', 'Critical']
            severity_counts['Severity'] = pd.Categorical(
                severity_counts['Severity'],
                categories=severity_order, ordered=True
            )
            severity_counts = severity_counts.sort_values('Severity')

            fig_sev = px.bar(
                severity_counts, x='Severity', y='Count',
                color='Severity',
                color_discrete_map=SEVERITY_COLORS
            )
            fig_sev.update_layout(
                height=350, margin=dict(t=30, b=30),
                showlegend=False, plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_sev, use_container_width=True)

    # Charts Row 2
    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("Events by Risk Category")
        if 'risk_category' in df.columns:
            cat_counts = df['risk_category'].value_counts().reset_index()
            cat_counts.columns = ['Category', 'Count']
            fig_cat = px.bar(
                cat_counts, y='Category', x='Count',
                orientation='h',
                color_discrete_sequence=[COLORS['primary']]
            )
            fig_cat.update_layout(
                height=350, margin=dict(t=30, b=30, l=10),
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_cat, use_container_width=True)

    with col_right2:
        st.subheader("Loss by Business Unit")
        if 'business_unit' in df.columns and 'net_loss_usd' in df.columns:
            unit_loss = df.groupby(
                'business_unit'
            )['net_loss_usd'].sum().reset_index()
            unit_loss.columns = ['Business Unit', 'Total Loss']
            fig_unit = px.pie(
                unit_loss, values='Total Loss', names='Business Unit',
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_unit.update_layout(height=350, margin=dict(t=30, b=30))
            st.plotly_chart(fig_unit, use_container_width=True)

    # Monthly Trend
    st.subheader("Monthly Risk Event Trend")
    if 'event_date' in df.columns:
        monthly = df.groupby(
            df['event_date'].dt.to_period('M')
        ).agg(
            event_count=('event_id', 'count'),
            avg_risk_score=('risk_score', 'mean'),
            total_loss=('net_loss_usd', 'sum')
        ).reset_index()
        monthly['event_date'] = monthly['event_date'].dt.to_timestamp()

        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Bar(
                x=monthly['event_date'], y=monthly['event_count'],
                name='Event Count', marker_color=COLORS['primary'],
                opacity=0.7
            ),
            secondary_y=False
        )
        fig_trend.add_trace(
            go.Scatter(
                x=monthly['event_date'], y=monthly['avg_risk_score'],
                name='Avg Risk Score', line=dict(
                    color=COLORS['danger'], width=2
                ),
                mode='lines+markers'
            ),
            secondary_y=True
        )
        fig_trend.update_layout(
            height=350, margin=dict(t=30, b=30),
            plot_bgcolor='rgba(0,0,0,0)',
            legend=dict(orientation='h', y=1.12)
        )
        fig_trend.update_yaxes(title_text="Event Count", secondary_y=False)
        fig_trend.update_yaxes(title_text="Avg Risk Score", secondary_y=True)
        st.plotly_chart(fig_trend, use_container_width=True)


# ============================================================
# PAGE 2: RISK ANALYSIS
# ============================================================
elif page == "Risk Analysis":
    st.title("🔍 Risk Analysis")
    st.markdown("Deep-dive into risk patterns and correlations.")

    tab1, tab2, tab3 = st.tabs([
        "Heatmap", "Root Cause Analysis", "Regional View"
    ])

    with tab1:
        st.subheader("Risk Heatmap: Category × Severity")
        if 'risk_category' in df.columns and 'severity' in df.columns:
            heatmap_data = pd.crosstab(
                df['risk_category'], df['severity']
            )
            severity_order = ['Low', 'Medium', 'High', 'Critical']
            heatmap_data = heatmap_data.reindex(
                columns=[s for s in severity_order if s in heatmap_data.columns]
            )

            fig_heat = px.imshow(
                heatmap_data, text_auto=True,
                color_continuous_scale='YlOrRd',
                labels=dict(color="Event Count")
            )
            fig_heat.update_layout(height=450)
            st.plotly_chart(fig_heat, use_container_width=True)

    with tab2:
        st.subheader("Root Cause Breakdown")
        if 'root_cause' in df.columns:
            col_a, col_b = st.columns(2)

            with col_a:
                cause_counts = df['root_cause'].value_counts().reset_index()
                cause_counts.columns = ['Root Cause', 'Count']
                fig_cause = px.pie(
                    cause_counts, values='Count', names='Root Cause',
                    color_discrete_sequence=px.colors.qualitative.Pastel
                )
                fig_cause.update_layout(height=400)
                st.plotly_chart(fig_cause, use_container_width=True)

            with col_b:
                if 'risk_score' in df.columns:
                    fig_box = px.box(
                        df, x='root_cause', y='risk_score',
                        color='root_cause',
                        labels={
                            'root_cause': 'Root Cause',
                            'risk_score': 'Risk Score'
                        }
                    )
                    fig_box.update_layout(
                        height=400, showlegend=False
                    )
                    st.plotly_chart(fig_box, use_container_width=True)

    with tab3:
        st.subheader("Risk by Region")
        if 'region' in df.columns:
            region_summary = df.groupby('region').agg(
                events=('event_id', 'count'),
                avg_risk=('risk_score', 'mean'),
                total_loss=('net_loss_usd', 'sum'),
                high_risk_pct=('high_risk_flag', 'mean')
            ).round(2).reset_index()

            region_summary['high_risk_pct'] = (
                region_summary['high_risk_pct'] * 100
            ).round(1)

            st.dataframe(
                region_summary.style.background_gradient(
                    subset=['avg_risk'], cmap='YlOrRd'
                ),
                use_container_width=True
            )

            fig_region = px.scatter(
                region_summary, x='events', y='avg_risk',
                size='total_loss', color='region',
                labels={
                    'events': 'Total Events',
                    'avg_risk': 'Avg Risk Score',
                    'total_loss': 'Total Loss'
                },
                title="Region Risk Profile"
            )
            fig_region.update_layout(height=400)
            st.plotly_chart(fig_region, use_container_width=True)


# ============================================================
# PAGE 3: PREDICTIVE MODELING
# ============================================================
elif page == "Predictive Modeling":
    st.title("🤖 Predictive Risk Classification")
    st.markdown(
        "Machine learning model to predict high-risk events "
        "and identify key risk factors."
    )

    required_cols = ['severity_numeric', 'control_numeric', 'net_loss_usd']
    has_required = all(c in df.columns for c in required_cols)

    if not has_required:
        st.warning(
            "Dataset missing required columns for modeling. "
            "Use the built-in dataset."
        )
        st.stop()

    col_model, col_info = st.columns([2, 1])

    with col_info:
        st.subheader("Model Settings")
        model_type = st.selectbox(
            "Algorithm",
            ['random_forest', 'gradient_boosting', 'logistic_regression'],
            format_func=lambda x: x.replace('_', ' ').title()
        )
        st.info(
            f"**Target:** High Risk Flag (risk_score ≥ "
            f"{RISK_THRESHOLDS['high']})\n\n"
            f"**Records:** {len(df):,}\n\n"
            f"**High Risk Events:** "
            f"{len(df[df['high_risk_flag']==1]):,} "
            f"({len(df[df['high_risk_flag']==1])/len(df)*100:.1f}%)"
        )
        train_button = st.button(
            "🚀 Train Model", use_container_width=True
        )

    with col_model:
        if train_button:
            with st.spinner("Training model..."):
                model, metrics, importance_df, test_data = \
                    train_risk_classifier(df, model_type)

            st.subheader("Model Performance")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{metrics['accuracy']}%")
            m2.metric("Precision", f"{metrics['precision']}%")
            m3.metric("Recall", f"{metrics['recall']}%")
            m4.metric("F1 Score", f"{metrics['f1_score']}%")

            if metrics['roc_auc']:
                st.metric("ROC-AUC", f"{metrics['roc_auc']}%")

            st.caption(
                f"5-Fold CV F1: {metrics['cv_f1_mean']}% "
                f"± {metrics['cv_f1_std']}% | "
                f"Train: {metrics['train_size']} | "
                f"Test: {metrics['test_size']}"
            )

            st.markdown("---")

            # Feature Importance
            st.subheader("Risk Factor Importance")
            fig_imp = px.bar(
                importance_df, x='Importance', y='Feature',
                orientation='h',
                color='Importance',
                color_continuous_scale='Blues'
            )
            fig_imp.update_layout(
                height=400, margin=dict(t=10),
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            # Confusion Matrix
            st.subheader("Confusion Matrix")
            cm = metrics['confusion_matrix']
            fig_cm = px.imshow(
                cm, text_auto=True,
                labels=dict(
                    x="Predicted", y="Actual", color="Count"
                ),
                x=['Low Risk', 'High Risk'],
                y=['Low Risk', 'High Risk'],
                color_continuous_scale='Blues'
            )
            fig_cm.update_layout(height=350)
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info(
                "👉 Select a model algorithm and click "
                "**Train Model** to begin."
            )


# ============================================================
# PAGE 4: TREND FORECASTING
# ============================================================
elif page == "Trend Forecasting":
    st.title("📈 Risk Trend Forecasting")
    st.markdown(
        "Time-series analysis and linear trend projection "
        "for risk score forecasting."
    )

    if 'event_date' not in df.columns:
        st.warning("Date column required for trend forecasting.")
        st.stop()

    forecast_days = st.slider(
        "Forecast Horizon (days)", 7, 90, 30
    )

    result = forecast_risk_trend(df, periods=forecast_days)

    if result:
        # Trend Summary
        col1, col2, col3 = st.columns(3)
        col1.metric("Trend Direction", result['trend_direction'])
        col2.metric("Trend Slope", f"{result['trend_slope']}")
        col3.metric("Forecast Avg Score", f"{result['forecast_avg']}")

        # Combined Actual + Forecast Chart
        st.subheader("Risk Score: Actual vs Forecast")
        fig_fc = px.line(
            result['combined'],
            x='event_date', y='avg_risk_score',
            color='type',
            color_discrete_map={
                'Actual': COLORS['primary'],
                'Forecast': COLORS['danger']
            },
            labels={
                'event_date': 'Date',
                'avg_risk_score': 'Avg Risk Score'
            }
        )
        fig_fc.update_layout(
            height=400, plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        # Moving Averages
        st.subheader("Moving Averages")
        daily = result['daily_data']
        fig_ma = go.Figure()
        fig_ma.add_trace(go.Scatter(
            x=daily['event_date'], y=daily['avg_risk_score'],
            name='Daily', mode='lines',
            line=dict(color=COLORS['neutral'], width=1),
            opacity=0.5
        ))
        fig_ma.add_trace(go.Scatter(
            x=daily['event_date'], y=daily['ma_7'],
            name='7-Day MA', mode='lines',
            line=dict(color=COLORS['primary'], width=2)
        ))
        fig_ma.add_trace(go.Scatter(
            x=daily['event_date'], y=daily['ma_30'],
            name='30-Day MA', mode='lines',
            line=dict(color=COLORS['danger'], width=2)
        ))
        fig_ma.update_layout(
            height=400, plot_bgcolor='rgba(0,0,0,0)',
            legend=dict(orientation='h', y=1.1)
        )
        st.plotly_chart(fig_ma, use_container_width=True)

        # Event Volume Forecast
        st.subheader("Monthly Event Volume")
        daily_counts = result['daily_data']
        monthly_vol = daily_counts.groupby(
            daily_counts['event_date'].dt.to_period('M')
        )['event_count'].sum().reset_index()
        monthly_vol['event_date'] = \
            monthly_vol['event_date'].dt.to_timestamp()

        fig_vol = px.bar(
            monthly_vol, x='event_date', y='event_count',
            color_discrete_sequence=[COLORS['primary']]
        )
        fig_vol.update_layout(
            height=300, plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_vol, use_container_width=True)


# ============================================================
# PAGE 5: DATA QUALITY
# ============================================================
elif page == "Data Quality":
    st.title("🔎 Data Quality & Lineage")
    st.markdown(
        "Data quality validation, source identification, "
        "and controls assessment."
    )

    quality = validate_data_quality(df)

    # Quality Score
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Quality Score", f"{quality['quality_score']}%")
    col2.metric("Total Records", f"{quality['total_records']:,}")
    col3.metric("Data Completeness", f"{quality['data_completeness']}%")
    col4.metric("Duplicate Records", f"{quality['duplicate_records']}")

    st.markdown("---")

    # Data Lineage
    st.subheader("📋 Data Lineage & Source Identification")
    lineage_data = {
        'Source': [
            'Internal Risk Event System',
            'External Risk Intelligence',
            'User Uploaded Data'
        ],
        'Type': ['Primary', 'Secondary', 'Ad-hoc'],
        'Format': ['CSV / Database', 'CSV / API', 'CSV Upload'],
        'Records': [
            2000 if data_source == "Built-in Dataset" else 'N/A',
            500 if external_df is not None else 'N/A',
            len(df) if data_source == "Upload Custom CSV" else 'N/A'
        ],
        'Refresh': ['Daily', 'Weekly', 'On-demand'],
        'Status': ['Active', 'Active', 'Active']
    }
    st.dataframe(
        pd.DataFrame(lineage_data),
        use_container_width=True, hide_index=True
    )

    # Null Analysis
    st.subheader("Missing Value Analysis")
    if quality['columns_with_nulls']:
        null_df = pd.DataFrame({
            'Column': list(quality['columns_with_nulls'].keys()),
            'Null Count': list(quality['columns_with_nulls'].values()),
            'Null %': list(quality['null_percentage'].values())
        })
        fig_null = px.bar(
            null_df, x='Column', y='Null %',
            color_discrete_sequence=[COLORS['warning']]
        )
        fig_null.update_layout(height=300)
        st.plotly_chart(fig_null, use_container_width=True)
    else:
        st.success("✅ No missing values detected.")

    # Column Statistics
    st.subheader("Column Statistics")
    st.dataframe(
        df.describe().round(2),
        use_container_width=True
    )

    # Schema
    st.subheader("Data Schema")
    schema = pd.DataFrame({
        'Column': df.columns,
        'Data Type': df.dtypes.astype(str).values,
        'Non-Null': df.notnull().sum().values,
        'Unique': df.nunique().values
    })
    st.dataframe(schema, use_container_width=True, hide_index=True)


# ============================================================
# PAGE 6: REPORT GENERATOR
# ============================================================
elif page == "Report Generator":
    st.title("📄 Report Generator")
    st.markdown(
        "Generate and export risk reports for stakeholder distribution. "
        "Reports are saved to `/reports` folder for "
        "Power Automate automated pickup."
    )

    st.subheader("Quick Summary")
    if 'risk_score' in df.columns:
        col1, col2, col3 = st.columns(3)
        col1.metric("Filtered Records", f"{len(df):,}")
        col2.metric(
            "Avg Risk Score",
            f"{df['risk_score'].mean():.1f}"
        )
        col3.metric(
            "High Risk %",
            f"{(df['high_risk_flag'].mean()*100):.1f}%"
            if 'high_risk_flag' in df.columns else "N/A"
        )

    st.markdown("---")

    col_gen, col_download = st.columns(2)

    with col_gen:
        st.subheader("Generate Full Report")
        if st.button("📊 Generate Summary Report", use_container_width=True):
            report_path, summary, category_df, high_risk_df = \
                generate_summary_report(df)
            st.success(f"✅ Report saved: `{report_path}`")
            st.write("**Summary Metrics:**")
            for k, v in summary.items():
                st.write(f"- **{k}:** {v}")

            if not category_df.empty:
                st.write("**Category Breakdown:**")
                st.dataframe(category_df, hide_index=True)

    with col_download:
        st.subheader("Download Filtered Data")
        st.write(f"Current filter: **{len(df):,}** records")

        csv_data = get_report_as_csv(df)
        st.download_button(
            label="⬇️ Download as CSV",
            data=csv_data,
            file_name=f"risk_report_filtered.csv",
            mime="text/csv",
            use_container_width=True
        )

        if 'risk_score' in df.columns:
            st.write("**Download High Risk Events Only:**")
            high_risk_only = df[
                df['risk_score'] >= RISK_THRESHOLDS['high']
            ]
            csv_high = get_report_as_csv(high_risk_only)
            st.download_button(
                label=f"⬇️ High Risk Only ({len(high_risk_only)} events)",
                data=csv_high,
                file_name="high_risk_events.csv",
                mime="text/csv",
                use_container_width=True
            )

    st.markdown("---")
    st.info(
        "💡 **Power Automate Integration:** Reports saved to `/reports` "
        "folder are automatically picked up by Power Automate flow, "
        "which sends email notifications to stakeholders with the "
        "attached report summary."
    )