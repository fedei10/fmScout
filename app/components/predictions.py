import pandas as pd
import plotly.express as px
import streamlit as st
from components.visuals import COLORS, bars, cards, choose, show
from services.store import model, report, table

from scoutiq.pipelines.inference import effects, inputs
from scoutiq.settings import FIGURES, PERFORMANCE, TARGET


def reference(task: str) -> pd.DataFrame:
    frame = table(task + "_population")
    ids = table("splits/" + task)
    train = frame[frame.player_id.isin(ids.loc[ids.split == "development", "player_id"])]
    values = inputs(train, task)
    med = values.median(numeric_only=True).to_dict()
    if "primary_position" in values:
        med["primary_position"] = values.primary_position.mode().iloc[0]
    return pd.DataFrame([med])


def classification(data: pd.DataFrame) -> None:
    player = choose(data)
    st.caption(
        "Recorded position · "
        + player.positions.iloc[0]
        + "  /  "
        + player.split.iloc[0]
        + " player"
    )
    x = inputs(player, "classification")
    if st.toggle("Enter custom statistics"):
        cols = st.columns(3)
        for i, f in enumerate(PERFORMANCE):
            x.loc[:, f] = cols[i % 3].number_input(
                f,
                min_value=0.0,
                max_value=100.0 if f == "pass_accuracy_pct" else None,
                value=float(x[f].iloc[0]),
                step=0.1,
                format="%.3f",
                key=str(player.player_id.iloc[0]) + f,
            )
        if ((x > data[PERFORMANCE].max()) | (x < data[PERFORMANCE].min())).any().any():
            st.warning(
                "Some inputs are outside the observed range. Interpret these probabilities cautiously."
            )
    normalized = st.checkbox("Normalize confusion matrices by recorded position", True)
    for col, name, title in zip(
        st.columns(2), ["logistic", "forest_classifier"], ["Logistic regression", "Random forest"]
    ):
        with col:
            pipe = model(name)
            label = pipe.predict(x)[0]
            st.subheader(f"{title} · {label}")
            p = pd.DataFrame({"Position": pipe.classes_, "Probability": pipe.predict_proba(x)[0]})
            fig = px.bar(
                p,
                x="Position",
                y="Probability",
                range_y=[0, 1.1],
                color="Position",
                color_discrete_map=COLORS,
                text_auto=".1%",
            )
            show(fig.update_layout(showlegend=False), 210)
            bars(
                effects(pipe, x, reference("classification"), label).head(4),
                "Change in predicted class probability",
            )
            kind = "normalized" if normalized else "counts"
            matrix = report(f"classification/{name}/{kind}.csv").set_index("Unnamed: 0")
            fig = px.imshow(
                matrix,
                text_auto=".1%" if normalized else "d",
                color_continuous_scale="Teal",
                labels={"x": "Predicted", "y": "Recorded"},
                aspect="auto",
            )
            st.markdown("**Holdout confusion matrix**")
            show(fig.update_layout(coloraxis_showscale=False), 255)
    st.caption(
        "Effects compare the current score with replacing one feature at a time by its development median. They do not add up to the prediction."
    )


def regression(data: pd.DataFrame) -> None:
    st.caption("2024/25 → 2025/26 · Conditional on reaching 900 minutes in each season")
    if st.toggle("Only held-out players", True):
        data = data[data.split == "test"]
    else:
        earlier = table("classification_population")
        data = earlier.merge(
            data[["player_id", TARGET, "split"]], on="player_id", how="left", validate="one_to_one"
        ).sort_values("player")
        data["split"] = data.split.fillna("unmatched")
    player = choose(data)
    row = player.iloc[0]
    st.caption(
        f"{row.team} · {row.primary_position} · {row.minutes} minutes · {row.goals} goals · {row.assists} assists · {row.split} player"
    )
    selected = report("regression/summary.json")["selected"]
    pipe = model(selected)
    x = inputs(player, "regression")
    prediction = pipe.predict(x)[0]
    cards(
        {
            "Previous G+A /90": f"{row.ga_p90:.3f}",
            "Forecast": f"{prediction:.3f}",
            "Observed": f"{row[TARGET]:.3f}" if pd.notna(row[TARGET]) else "Unavailable",
            "Actual − forecast": f"{row[TARGET] - prediction:+.3f}"
            if pd.notna(row[TARGET])
            else "—",
        }
    )
    if row.split == "unmatched":
        st.info(
            "No eligible following-season record. This hypothetical rate assumes sufficient future minutes and cannot be scored."
        )
    elif row.split == "development":
        st.warning(
            "This player contributed to model fitting. Use the held-out view to judge errors."
        )
    left, right = st.columns(2)
    with left:
        bars(effects(pipe, x, reference("regression")).head(7), "Change in predicted G+A /90")
        st.caption(
            "Each bar compares the forecast against a single replacement by the development median or most common position. Effects are neither additive nor causal."
        )
    with right:
        errors = report(f"regression/{selected}/predictions.csv")
        fig = px.histogram(
            errors,
            x="residual",
            nbins=22,
            color_discrete_sequence=["#37d6a1"],
            labels={"residual": "Actual minus predicted"},
        )
        if pd.notna(row[TARGET]):
            fig.add_vline(x=row[TARGET] - prediction, line_color="#ffc878")
        st.markdown("**Holdout errors**")
        show(fig, 270)
    st.caption(
        "Selected by development MAE · "
        + selected.replace("_", " ")
        + ". This is one historical transition."
    )


def evaluation() -> None:
    task = st.selectbox("Research question", ["classification", "scouting", "regression"])
    summary = report(task + "/summary.json")
    name = summary["selected"]
    key = {"classification": "macro F1", "scouting": "MRR", "regression": "MAE"}[task]
    st.subheader("Selected on validation · " + name.replace("_", " "))
    st.caption(
        f"Five-fold {key} mean and standard deviation. Other performance columns use the player holdout."
    )
    st.dataframe(
        report(task + "/comparison.csv").drop(columns="training_seconds").round(4),
        hide_index=True,
        width="stretch",
    )
    if task == "scouting":
        st.markdown("**Identity retrieval by earlier position**")
        st.dataframe(report(f"scouting/{name}/by_position.csv").round(3), hide_index=True)
        st.markdown("**Weight sensitivity on development players**")
        st.dataframe(report("scouting/advanced/search.csv").iloc[:, :4].round(4), hide_index=True)
        st.caption(
            "Identity retrieval measures style stability. Shortlist overlap excludes the query identity. Neither establishes tactical suitability."
        )
        return
    name = st.selectbox(
        "Inspect model", list(summary["models"]), index=list(summary["models"]).index(name)
    )
    st.image(str(FIGURES / task / name / "diagnostics.png"), width="stretch")
    if name not in ("dummy", "persistence"):
        imp = report(f"{task}/{name}/importance.csv").set_index("feature")
        bars(imp.importance, "Permutation importance · holdout score deterioration")
    groups = ["class", "role"] if task == "classification" else ["primary_position", "minutes"]
    for group in groups:
        st.markdown("**Breakdown by " + group.replace("_", " ") + "**")
        st.dataframe(report(f"{task}/{name}/by_{group}.csv").round(4), hide_index=True)
    st.caption(
        "Single and multi-role means are error rates."
        if task == "classification"
        else "Group means are absolute errors by earlier role and minutes. Only returning players are represented."
    )
