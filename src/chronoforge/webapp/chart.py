"""Plotly chart builders for ChronoForge webapp."""

from __future__ import annotations

import polars as pl


def build_forecast_chart(df: pl.DataFrame, title: str = "") -> str:
    """Build an interactive Plotly forecast chart and return JSON.

    Parameters
    ----------
    df:
        DataFrame with columns: ``ts`` (datetime), ``y_hat`` (float),
        and optionally ``actual``, ``lower_90``, ``upper_90``.
    title:
        Chart title.

    Returns
    -------
    str
        Plotly figure serialised as JSON (pass ``| safe`` in Jinja2).
    """
    import plotly.graph_objects as go  # noqa: PLC0415
    import plotly.io as pio  # noqa: PLC0415

    fig = go.Figure()

    if df.is_empty():
        fig.update_layout(
            template="plotly_white",
            height=400,
            margin=dict(t=30, b=20, l=20, r=20),
            title=title or "No forecast data available",
            annotations=[
                dict(
                    text="Run a forecast first to see results here.",
                    x=0.5, y=0.5, showarrow=False,
                    xref="paper", yref="paper",
                    font=dict(size=14, color="#94a3b8"),
                )
            ],
        )
        return pio.to_json(fig)

    ts = df["ts"].to_list()

    # 90 % CI band (if present)
    if "lower_90" in df.columns and "upper_90" in df.columns:
        lo = df["lower_90"].to_list()
        hi = df["upper_90"].to_list()
        if any(v is not None for v in lo):
            fig.add_trace(go.Scatter(
                x=ts + ts[::-1],
                y=hi + lo[::-1],
                fill="toself",
                fillcolor="rgba(59,130,246,0.12)",
                line=dict(width=0),
                name="90 % CI",
                hoverinfo="skip",
            ))

    # Actual prices (if present)
    if "actual" in df.columns and df["actual"].drop_nulls().len() > 0:
        fig.add_trace(go.Scatter(
            x=ts,
            y=df["actual"].to_list(),
            name="Actual",
            line=dict(color="#0f172a", width=1.5),
            mode="lines",
        ))

    # Point forecast
    fig.add_trace(go.Scatter(
        x=ts,
        y=df["y_hat"].to_list(),
        name="Forecast",
        line=dict(color="#3b82f6", width=2),
        mode="lines",
    ))

    fig.update_layout(
        template="plotly_white",
        height=400,
        margin=dict(t=30, b=20, l=40, r=20),
        title=title,
        legend=dict(orientation="h", y=-0.15),
        yaxis_title="EUR/MWh",
        hovermode="x unified",
    )
    return pio.to_json(fig)


def build_compare_chart(
    forecasts: dict[str, pl.DataFrame],
    actual: pl.Series | None = None,
) -> str:
    """Overlay multiple model forecasts on a single chart.

    Parameters
    ----------
    forecasts:
        Mapping from model name to DataFrame with ``ts`` and ``y_hat``.
    actual:
        Optional actual price series aligned to the same timestamps.

    Returns
    -------
    str
        Plotly figure as JSON.
    """
    import plotly.graph_objects as go  # noqa: PLC0415
    import plotly.io as pio  # noqa: PLC0415

    _COLORS = [
        "#3b82f6", "#ef4444", "#22c55e", "#f59e0b",
        "#8b5cf6", "#06b6d4", "#ec4899",
    ]

    fig = go.Figure()

    if actual is not None:
        # Use timestamps from the first model
        first_df = next(iter(forecasts.values()), pl.DataFrame())
        if not first_df.is_empty():
            fig.add_trace(go.Scatter(
                x=first_df["ts"].to_list(),
                y=actual.to_list(),
                name="Actual",
                line=dict(color="#0f172a", width=1.5, dash="dot"),
            ))

    for idx, (model_name, df) in enumerate(forecasts.items()):
        if df.is_empty():
            continue
        fig.add_trace(go.Scatter(
            x=df["ts"].to_list(),
            y=df["y_hat"].to_list(),
            name=model_name,
            line=dict(color=_COLORS[idx % len(_COLORS)], width=2),
        ))

    fig.update_layout(
        template="plotly_white",
        height=450,
        margin=dict(t=30, b=20, l=40, r=20),
        legend=dict(orientation="h", y=-0.15),
        yaxis_title="EUR/MWh",
        hovermode="x unified",
    )
    return pio.to_json(fig)


# ---------------------------------------------------------------------------
# NHL charts
# ---------------------------------------------------------------------------


def build_nhl_team_chart(df: pl.DataFrame, team: str, stat: str = "goals") -> str:
    """Line chart of per-game goals or shots for one team."""
    import plotly.graph_objects as go
    import plotly.io as pio

    fig = go.Figure()
    if df.is_empty():
        fig.update_layout(
            template="plotly_white", height=350,
            title=f"No data for {team}",
            annotations=[dict(
                text="No game data available.", x=0.5, y=0.5,
                showarrow=False, xref="paper", yref="paper",
                font=dict(size=14, color="#94a3b8"),
            )],
        )
        return pio.to_json(fig)

    y_vals = df["y"].to_list()
    ts_vals = df["timestamp"].to_list()
    avg_val = sum(v for v in y_vals if v is not None) / max(len([v for v in y_vals if v is not None]), 1)

    # Color each point above/below season average
    marker_colors = ["#22c55e" if (v or 0) >= avg_val else "#ef4444" for v in y_vals]

    fig.add_trace(go.Scatter(
        x=ts_vals,
        y=y_vals,
        mode="lines+markers",
        name=stat.title(),
        line=dict(color="#3b82f6", width=1.5),
        marker=dict(size=6, color=marker_colors, line=dict(width=1, color="white")),
        hovertemplate=f"<b>%{{x|%Y-%m-%d}}</b><br>{stat.title()}: %{{y}}<extra></extra>",
    ))
    # Season average reference line
    fig.add_hline(
        y=avg_val, line_dash="dot", line_color="#94a3b8", line_width=1,
        annotation_text=f"avg {avg_val:.2f}", annotation_position="top right",
        annotation_font_size=11, annotation_font_color="#94a3b8",
    )
    # 10-game rolling average
    if len(df) >= 5:
        rolling = df["y"].rolling_mean(window_size=min(10, len(df))).to_list()
        fig.add_trace(go.Scatter(
            x=ts_vals,
            y=rolling,
            mode="lines",
            name="10-game avg",
            line=dict(color="#f59e0b", width=2, dash="dash"),
            hovertemplate="10-game avg: %{y:.2f}<extra></extra>",
        ))

    fig.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(t=30, b=20, l=40, r=20),
        title=f"{team} — {stat.title()} per game",
        legend=dict(orientation="h", y=-0.18),
        yaxis_title=stat.title(),
        hovermode="x unified",
    )
    return pio.to_json(fig)


def build_nhl_forecast_chart(history: pl.DataFrame, forecast: pl.DataFrame, team: str, stat: str = "goals") -> str:
    """Overlay historical actuals + model forecast for an NHL time series."""
    import plotly.graph_objects as go
    import plotly.io as pio

    fig = go.Figure()

    if not history.is_empty():
        fig.add_trace(go.Scatter(
            x=history["timestamp"].to_list(),
            y=history["y"].to_list(),
            mode="lines+markers",
            name="Historical",
            line=dict(color="#0f172a", width=1.5),
            marker=dict(size=5),
        ))

    if not forecast.is_empty():
        fig.add_trace(go.Scatter(
            x=forecast["timestamp"].to_list(),
            y=forecast["y_hat"].to_list(),
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#3b82f6", width=2, dash="dash"),
            marker=dict(size=6, symbol="diamond"),
        ))

    fig.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(t=30, b=20, l=40, r=20),
        title=f"{team} — {stat.title()} forecast",
        legend=dict(orientation="h", y=-0.18),
        yaxis_title=stat.title(),
        hovermode="x unified",
    )
    return pio.to_json(fig)


def build_nhl_standings_chart(df: pl.DataFrame) -> str:
    """Horizontal bar chart of wins by team, colored by win %."""
    import plotly.graph_objects as go
    import plotly.io as pio

    fig = go.Figure()
    if df.is_empty():
        return pio.to_json(fig)

    teams = df["team"].to_list()
    wins = df["wins"].to_list()
    gp = df["gp"].to_list()
    pcts = [w / g * 100 if g > 0 else 0 for w, g in zip(wins, gp)]

    # Color scale: red → yellow → green by win %
    colors = []
    for p in pcts:
        if p >= 60:
            colors.append("#22c55e")
        elif p >= 50:
            colors.append("#3b82f6")
        elif p >= 40:
            colors.append("#f59e0b")
        else:
            colors.append("#ef4444")

    fig.add_trace(go.Bar(
        x=wins,
        y=teams,
        orientation="h",
        marker_color=colors,
        text=[f"{w}W · {p:.0f}%" for w, p in zip(wins, pcts)],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Wins: %{x}<br>Win%%: %{customdata:.1f}%%<extra></extra>",
        customdata=pcts,
    ))
    fig.update_layout(
        template="plotly_white",
        height=max(300, len(df) * 26),
        margin=dict(t=10, b=20, l=60, r=80),
        xaxis_title="Wins",
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    return pio.to_json(fig)
