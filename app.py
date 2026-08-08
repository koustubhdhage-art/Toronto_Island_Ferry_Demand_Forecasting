from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecasting import (
    DEFAULT_HORIZONS,
    MODEL_OPTIONS,
    TARGET_OPTIONS,
    evaluate_models,
    forecast_next,
    load_and_prepare,
    metric_table,
)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "Toronto_Island_Ferry_Tickets.csv"

st.set_page_config(
    page_title="Toronto Ferry Demand Forecasting",
    page_icon="⛴️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Preparing the time series and engineering features...")
def get_dataset(path: str, target: str):
    return load_and_prepare(path, target=target)


@st.cache_data(show_spinner="Training the selected forecasting models...")
def get_forecast(
    path: str,
    target: str,
    model_name: str,
    forecast_horizon: int,
    training_rows: int,
):
    dataset = load_and_prepare(path, target=target)
    return forecast_next(
        dataset,
        model_name=model_name,
        horizons=[forecast_horizon],
        max_training_rows=training_rows,
    )


@st.cache_data(show_spinner="Running time-based validation...")
def get_evaluation(
    path: str,
    target: str,
    model_names: tuple[str, ...],
    horizons: tuple[int, ...],
    max_training_rows: int,
):
    dataset = load_and_prepare(path, target=target)
    return evaluate_models(
        dataset,
        model_names=list(model_names),
        horizons=list(horizons),
        max_training_rows=max_training_rows,
    )


def make_history_chart(dataset, target: str, days: int) -> go.Figure:
    frame = dataset.frame.tail(days * 96).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame[target],
            mode="lines",
            name=target,
            line=dict(color="#1677ff", width=1.7),
        )
    )
    if "is_interpolated" in frame.columns:
        imputed = frame[frame["is_interpolated"]]
        if not imputed.empty:
            fig.add_trace(
                go.Scatter(
                    x=imputed.index,
                    y=imputed[target],
                    mode="markers",
                    name="Interpolated intervals",
                    marker=dict(color="#f59e0b", size=5),
                )
            )
    fig.update_layout(
        title=f"Recent {days}-day demand history",
        xaxis_title="Timestamp",
        yaxis_title="Tickets per 15-minute interval",
        hovermode="x unified",
        height=390,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def make_forecast_chart(dataset, forecast_frame: pd.DataFrame, target: str) -> go.Figure:
    history = dataset.frame.tail(96 * 2)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history[target],
            mode="lines",
            name="Recent actual",
            line=dict(color="#334155", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_frame["timestamp"],
            y=forecast_frame["upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_frame["timestamp"],
            y=forecast_frame["lower"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(22,119,255,0.16)",
            line=dict(width=0),
            name="95% prediction interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_frame["timestamp"],
            y=forecast_frame["forecast"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#1677ff", width=3),
            marker=dict(size=7),
        )
    )
    fig.update_layout(
        title="Short-term demand forecast",
        xaxis_title="Timestamp",
        yaxis_title="Tickets per 15-minute interval",
        hovermode="x unified",
        height=430,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def main() -> None:
    st.title("Toronto Island Ferry Demand Forecasting")
    st.caption(
        "A short-term predictive decision-support system for ferry ticket sales "
        "and redemptions."
    )

    if not DATA_PATH.exists():
        st.error(f"Dataset not found at {DATA_PATH}. Place the CSV in the project's data folder.")
        st.stop()

    with st.sidebar:
        st.header("Forecast controls")
        target = st.selectbox("Forecast target", TARGET_OPTIONS, index=0)
        model_name = st.selectbox("Forecasting model", MODEL_OPTIONS, index=2)
        horizon_label = st.selectbox(
            "Forecast horizon",
            list(DEFAULT_HORIZONS.keys()),
            index=2,
        )
        horizon = DEFAULT_HORIZONS[horizon_label]
        history_days = st.slider("History shown", min_value=7, max_value=90, value=30, step=7)
        training_rows = st.select_slider(
            "Maximum training observations",
            options=[20_000, 40_000, 60_000, 100_000],
            value=60_000,
            help="A cap keeps the dashboard responsive while preserving a time-ordered training window.",
        )
        st.divider()
        st.info(
            "The data is split chronologically. No random shuffling is used, so "
            "validation represents a real future forecast."
        )

    dataset = get_dataset(str(DATA_PATH), target)
    summary = dataset.summary

    cards = st.columns(4)
    cards[0].metric("Records used", f"{summary['prepared_rows']:,}")
    cards[1].metric("Time span", f"{summary['span_days']:,} days")
    cards[2].metric("Missing intervals", f"{summary['missing_intervals']:,}")
    cards[3].metric("Interpolated", f"{summary['interpolated_intervals']:,}")

    tabs = st.tabs(["Overview", "Forecast", "Model evaluation", "Data quality", "Methodology"])

    with tabs[0]:
        st.subheader("Operational demand at a glance")
        st.plotly_chart(make_history_chart(dataset, target, history_days), use_container_width=True)
        left, right = st.columns(2)
        with left:
            st.markdown("#### What this supports")
            st.write(
                "The forecast can help ferry operations prepare staffing, queue "
                "management, and safety capacity before a demand spike occurs."
            )
            st.write(
                "Use the controls in the sidebar to switch between sales, redemptions, "
                "and combined ticket demand."
            )
        with right:
            st.markdown("#### Dataset profile")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Measure": [
                            "Original rows",
                            "Prepared 15-minute rows",
                            "First timestamp",
                            "Last timestamp",
                            "Median demand",
                            "Peak demand",
                        ],
                        "Value": [
                            f"{summary['original_rows']:,}",
                            f"{summary['prepared_rows']:,}",
                            summary["start"].strftime("%Y-%m-%d %H:%M"),
                            summary["end"].strftime("%Y-%m-%d %H:%M"),
                            f"{summary['median_target']:.1f}",
                            f"{summary['max_target']:.0f}",
                        ],
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

    with tabs[1]:
        st.subheader(f"{horizon_label} forecast for {target}")
        forecast_frame = get_forecast(
            str(DATA_PATH), target, model_name, horizon, training_rows
        )
        st.plotly_chart(
            make_forecast_chart(dataset, forecast_frame, target),
            use_container_width=True,
        )
        f1, f2, f3 = st.columns(3)
        f1.metric("Expected demand", f"{forecast_frame['forecast'].sum():,.0f} tickets")
        f2.metric(
            "Peak interval",
            f"{forecast_frame['forecast'].max():,.0f} tickets",
        )
        f3.metric(
            "Average uncertainty",
            f"±{forecast_frame['interval_width'].mean() / 2:,.1f}",
        )
        st.markdown("#### Forecast table")
        display = forecast_frame.copy()
        display["timestamp"] = display["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        for column in ["forecast", "lower", "upper", "interval_width"]:
            display[column] = display[column].round(2)
        st.dataframe(display, hide_index=True, use_container_width=True)
        st.download_button(
            "Download forecast CSV",
            forecast_frame.to_csv(index=False).encode("utf-8"),
            file_name="ferry_demand_forecast.csv",
            mime="text/csv",
        )

    with tabs[2]:
        st.subheader("Time-based model comparison")
        st.write(
            "Run the comparison to calculate MAE, RMSE, MAPE, peak miss rate, and "
            "prediction-interval width for every model and forecast horizon."
        )
        if st.button("Run full model comparison", type="primary"):
            model_names = tuple(MODEL_OPTIONS)
            horizons = tuple(sorted(set(DEFAULT_HORIZONS.values())))
            results = get_evaluation(
                str(DATA_PATH), target, model_names, horizons, training_rows
            )
            st.session_state["evaluation_results"] = results
            st.session_state["evaluation_target"] = target

        results = st.session_state.get("evaluation_results")
        if results is not None and st.session_state.get("evaluation_target") == target:
            table = metric_table(results)
            st.dataframe(
                table.style.format(
                    {
                        "MAE": "{:,.2f}",
                        "RMSE": "{:,.2f}",
                        "MAPE (%)": "{:,.2f}",
                        "Peak miss rate (%)": "{:,.2f}",
                        "95% interval width": "{:,.2f}",
                    }
                ),
                use_container_width=True,
            )
            best = table.sort_values("RMSE").iloc[0]
            st.success(
                f"Best observed RMSE: {best['Model']} at {best['Horizon']} "
                f"with RMSE {best['RMSE']:.2f}."
            )
            chart = go.Figure()
            for name in table["Model"].unique():
                subset = table[table["Model"] == name].sort_values("Horizon steps")
                chart.add_trace(
                    go.Scatter(
                        x=subset["Horizon"],
                        y=subset["RMSE"],
                        mode="lines+markers",
                        name=name,
                    )
                )
            chart.update_layout(
                title="RMSE increases as the forecast looks further ahead",
                xaxis_title="Forecast horizon",
                yaxis_title="RMSE",
                height=390,
                margin=dict(l=10, r=10, t=55, b=10),
            )
            st.plotly_chart(chart, use_container_width=True)
            st.download_button(
                "Download evaluation results",
                table.to_csv(index=False).encode("utf-8"),
                file_name="model_evaluation_results.csv",
                mime="text/csv",
            )
        else:
            st.info("Click the button to run the reproducible chronological comparison.")

    with tabs[3]:
        st.subheader("Data quality and preparation")
        quality = pd.DataFrame(
            {
                "Check": [
                    "Original rows",
                    "Duplicate timestamps removed",
                    "Expected 15-minute intervals",
                    "Missing intervals detected",
                    "Short gaps interpolated",
                    "Remaining prepared rows",
                ],
                "Result": [
                    summary["original_rows"],
                    summary["duplicates_removed"],
                    summary["expected_intervals"],
                    summary["missing_intervals"],
                    summary["interpolated_intervals"],
                    summary["prepared_rows"],
                ],
            }
        )
        st.dataframe(quality, hide_index=True, use_container_width=True)
        st.warning(
            "Only short internal gaps are interpolated. Longer gaps are not invented; "
            "they are masked out of the modeling table."
        )

    with tabs[4]:
        st.subheader("Forecasting methodology")
        st.markdown(
            """
            **Time-series preparation**
            - Timestamps are parsed, deduplicated, sorted, and aligned to a strict 15-minute grid.
            - Internal gaps of up to one hour are interpolated; longer gaps remain masked.

            **Features**
            - Lag values at t-1, t-2, t-4, t-8, t-12, t-24, and t-96.
            - Shifted rolling mean, standard deviation, and maximum.
            - Hour, day of week, month, weekend, and cyclical time encodings.

            **Validation**
            - A chronological 80/20 train-test split is used.
            - Direct forecasting is evaluated at 15 minutes, 30 minutes, 1 hour, and 2 hours.
            - MAE, RMSE, MAPE, peak miss rate, and empirical 95% interval width are reported.

            **Uncertainty**
            - Prediction intervals are estimated from the validation residual standard deviation.
            - They communicate expected forecast risk; they are not a guarantee of outcomes.
            """
        )
        st.link_button(
            "Open Toronto Parks, Forestry & Recreation reference",
            "https://www.toronto.ca/city-government/accountability-operations-customer-service/city-administration/staff-directory-divisions-and-customer-service/parks-forestry-recreation/",
        )


if __name__ == "__main__":
    main()