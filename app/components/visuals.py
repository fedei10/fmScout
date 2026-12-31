from collections.abc import Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scoutiq.settings import PERFORMANCE

GREEN = "#37d6a1"
BLUE = "#91b9ff"
GOLD = "#ffc878"
COLORS = {"DF": BLUE, "MF": GREEN, "FW": GOLD}
LABELS = [
    "Shots",
    "Passes",
    "Tackles",
    "Accuracy %",
    "Key passes",
    "Dribbles",
    "Interceptions",
    "Aerials won",
    "Recoveries",
    "Crosses",
    "Clearances",
    "Final third",
]
LABEL = dict(zip(PERFORMANCE, LABELS))


def show(fig: go.Figure, height: int = 340) -> None:
    fig.update_xaxes(gridcolor="#254057", zerolinecolor="#456377", automargin=True)
    fig.update_yaxes(gridcolor="#254057", zerolinecolor="#456377", automargin=True)
    fig.update_layout(
        height=height,
        margin={"l": 12, "r": 12, "t": 28, "b": 25},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c8deeb",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1, "xanchor": "right"},
    )
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


def cards(items: dict) -> None:
    for col, (title, value) in zip(st.columns(len(items)), items.items()):
        col.metric(title, value)


def choose(data: pd.DataFrame, label: str = "Player") -> pd.DataFrame:
    options = data.set_index("player_id")
    names = (options.player + " · " + options.team).to_dict()
    pid = st.selectbox(label, list(names), format_func=names.get)
    return data[data.player_id == pid]


def pitch(data: pd.DataFrame) -> None:
    """Position totals on a schematic pitch. No tracking coordinates are implied."""
    counts = data.primary_position.value_counts()
    cells = ""
    for x, code, title in [
        (104, "DF", "Defenders"),
        (310, "MF", "Midfielders"),
        (516, "FW", "Forwards"),
    ]:
        n = counts.get(code, 0)
        cells += f"""<g text-anchor="middle" fill="#f4fffb" font-family="sans-serif">
        <rect x="{x - 80}" y="78" width="160" height="140" rx="12" fill="#0a2533" stroke="{COLORS[code]}"/>
        <text x="{x}" y="112" font-size="18">{title}</text>
        <text x="{x}" y="163" font-size="44" font-weight="700">{n}</text>
        <text x="{x}" y="195" fill="{COLORS[code]}" font-size="19">{n / len(data):.1%}</text></g>"""
    st.markdown(
        f"""<svg viewBox="0 0 620 296" width="100%" role="img" aria-label="Position distribution">
    <rect width="620" height="296" rx="12" fill="#0d423c"/>
    <g fill="none" stroke="#418577" stroke-width="2"><path d="M15 15H605V281H15Z M310 15V281 M15 59H112V237H15 M605 59H508V237H605"/>
    <circle cx="310" cy="148" r="64"/></g>{cells}</svg>""",
        unsafe_allow_html=True,
    )


def radar(players: Iterable[pd.Series], group: pd.DataFrame) -> None:
    players = list(players)
    fig = go.Figure()
    for color, row in zip([GREEN, BLUE], players):
        ranks = group[PERFORMANCE].le(row[PERFORMANCE].astype(float)).mean() * 100
        fig.add_trace(
            go.Scatterpolar(
                r=ranks.tolist() + [ranks.iloc[0]],
                theta=LABELS + [LABELS[0]],
                name=row.player,
                line_color=color,
                fill="toself",
                hovertemplate="%{theta} · %{r:.0f}th<extra></extra>",
            )
        )
    fig.update_layout(
        polar={
            "bgcolor": "#10253a",
            "radialaxis": {"range": [0, 100], "showticklabels": False, "gridcolor": "#31516a"},
            "angularaxis": {"gridcolor": "#31516a", "tickfont_size": 11},
        }
    )
    fig.update_layout(
        margin={"l": 80, "r": 80, "t": 45, "b": 55},
        height=450,
        legend={"orientation": "h", "y": -0.15},
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#d4e5ef",
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    st.caption(
        f"Percent of {len(group):,} peers at or below each value. Larger values indicate higher rates, not necessarily better play."
    )


def compare(players: list, group: pd.DataFrame) -> None:
    first, second = st.columns([1.1, 1])
    with first:
        radar(players, group)
    with second:
        stats = pd.DataFrame({r.player: r[PERFORMANCE].astype(float) for r in players})
        stats["Peer median"] = group[PERFORMANCE].median()
        stats["Percentile"] = group[PERFORMANCE].le(stats.iloc[:, 0]).mean() * 100
        st.dataframe(stats.rename(index=LABEL).round(2), height=458)
        st.caption("Per 90 except pass accuracy. Percentile refers to the first player.")


def bars(values: pd.Series, title: str) -> None:
    values = values.rename(index=LABEL).sort_values()
    st.markdown(f"**{title}**")
    show(
        go.Figure(
            go.Bar(
                y=values.index,
                x=values,
                orientation="h",
                marker_color=[GREEN if v >= 0 else GOLD for v in values],
                hovertemplate="%{x:.3f}<extra></extra>",
            )
        ),
        max(210, len(values) * 26 + 55),
    )
