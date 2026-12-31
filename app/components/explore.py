import pandas as pd
import plotly.express as px
import streamlit as st
from components.visuals import COLORS, cards, choose, compare, pitch, show
from services.store import model, report

from scoutiq.models.scouting import recommend


def overview(data: pd.DataFrame) -> None:
    cards(
        {
            "Outfield players": f"{len(data):,}",
            "Clubs": data.team.nunique(),
            "Leagues": data.league.nunique(),
            "Recorded goals": f"{data.goals.sum():,}",
            "Assists": f"{data.assists.sum():,}",
        }
    )
    left, right = st.columns([1.12, 1])
    with left:
        st.subheader("Where players line up")
        pitch(data)
        st.caption("Primary position only. Each player appears once per season.")
    with right:
        st.subheader("Shots and creativity")
        fig = px.scatter(
            data,
            x="shots_p90",
            y="key_passes_p90",
            color="primary_position",
            color_discrete_map=COLORS,
            hover_name="player",
            hover_data=["team", "minutes"],
            opacity=0.72,
            labels={
                "shots_p90": "Shots /90",
                "key_passes_p90": "Key passes /90",
                "primary_position": "Role",
            },
        )
        show(fig, 305)
    st.subheader("Offensive leaders")
    st.dataframe(
        data.nlargest(8, "ga_p90")[
            [
                "player",
                "team",
                "league",
                "primary_position",
                "minutes",
                "goals",
                "assists",
                "ga_p90",
            ]
        ].round(3),
        hide_index=True,
        width="stretch",
    )
    st.markdown("""### Three scouting questions
- How accurately can performance statistics distinguish defenders, midfielders and forwards?
- Does adding nine style features improve cross-season identity retrieval?
- Can earlier performance improve on repeating last season’s G+A rate?""")


def explorer(data: pd.DataFrame) -> None:
    row = choose(data).iloc[0]
    st.subheader(row.player)
    st.caption(f"{row.team} · {row.league} · {row.nation} · Age {row.age} · {row.positions}")
    cards(
        {
            "Minutes": int(row.minutes),
            "Goals": int(row.goals),
            "Assists": int(row.assists),
            "Goals /90": f"{row.goals_p90:.2f}",
            "Assists /90": f"{row.assists_p90:.2f}",
            "G+A /90": f"{row.ga_p90:.2f}",
        }
    )
    peers = data[data.primary_position == row.primary_position]
    others = peers[peers.player_id != row.player_id]
    opponent = choose(others, "Compare within " + row.primary_position).iloc[0]
    compare([row, opponent], peers)


def scouting(data: pd.DataFrame) -> None:
    left, mid, right = st.columns([2, 1, 1])
    with left:
        ref = choose(data, "Reference player")
    with mid:
        name = st.selectbox(
            "Profile",
            ["advanced", "baseline"],
            format_func=lambda n: "12 features" if n == "advanced" else "3 features",
        )
    with right:
        metric = st.selectbox("Distance", ["cosine", "euclidean"])
    pipe = model(name)
    defaults = report("scouting/summary.json")["models"][name]["best_params"]["weights"]
    with st.expander("Candidate filters", expanded=True):
        pool = data
        for col, field in zip(st.columns(3), ["primary_position", "league", "team"]):
            options = col.multiselect(field.replace("_", " ").title(), sorted(data[field].unique()))
            if options:
                pool = pool[pool[field].isin(options)]
        a, b, c = st.columns(3)
        lo, hi = a.slider(
            "Age",
            int(data.age.min()),
            int(data.age.max()),
            (int(data.age.min()), int(data.age.max())),
        )
        minimum = b.slider("Minimum minutes", 900, 3450, 900, 50)
        k = c.slider("Shortlist size", 1, 30, 10)
        pool = pool[pool.age.between(lo, hi) & (pool.minutes >= minimum)]
    with st.expander("Feature weights"):
        columns = st.columns(3)
        weights = {
            f: columns[i % 3].slider(
                f, 0.0, 3.0, float(defaults.get(f, 1)), 0.25, key=f"{name}_{f}"
            )
            for i, f in enumerate(pipe.feature_names_in_)
        }
    if not any(weights.values()):
        st.warning("Keep at least one positive feature weight.")
        return
    shortlist = recommend(pipe, ref, pool, weights, k, metric)
    if shortlist.empty:
        st.info("No other players match. Try widening the age range or clearing a filter.")
        return
    shortlisted = shortlist.reset_index(drop=True)
    shortlisted.index += 1
    score = "similarity" if metric == "cosine" else "distance"
    st.subheader(f"Closest to {ref.player.iloc[0]}")
    st.caption(
        ("Higher cosine similarity" if metric == "cosine" else "Lower Euclidean distance")
        + " means a closer match. The final column shows the smallest differences in the weighted profile."
    )
    st.dataframe(
        shortlisted[
            [score, "player", "team", "primary_position", "age", "minutes", "closest_dimensions"]
        ].round(3),
        width="stretch",
    )
    other = choose(shortlist, "Inspect match").iloc[0]
    compare([ref.iloc[0], other], data)
