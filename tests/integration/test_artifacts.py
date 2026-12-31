"""Run after evaluate_all.py to verify the full saved experiment."""

import numpy as np
import pandas as pd
import pytest

from scoutiq.data.ingestion import fingerprint
from scoutiq.pipelines.inference import inputs, load_model, summary
from scoutiq.pipelines.preparation import population
from scoutiq.pipelines.scouting import retrieval
from scoutiq.settings import ARTIFACTS, LATE, METRICS, PROCESSED

pytestmark = pytest.mark.skipif(
    not (ARTIFACTS / "advanced.joblib").exists(), reason="Build models first"
)


@pytest.mark.parametrize("task", ["classification", "regression", "scouting"])
def test_saved_runs(task):
    results = summary(task)
    assert results["sha256"] == fingerprint()
    scores = pd.read_csv(METRICS / task / "comparison.csv").set_index("model")
    assert (
        scores.cv_mean.idxmin() if task == "regression" else scores.cv_mean.idxmax()
    ) == results["selected"]
    frame = population(task)
    test = frame[frame.split == "test"]
    assert test.player_id.is_unique
    for name, entry in results["models"].items():
        pred = pd.read_csv(METRICS / task / name / "predictions.csv")
        assert list(pred.player_id) == list(test.player_id)
        model = load_model(name)
        if task == "scouting":
            gallery = pd.read_csv(PROCESSED / "players_features.csv")
            gallery = gallery[(gallery.season == LATE) & gallery.player_id.isin(test.player_id)]
            ranks, others = retrieval(model, test, gallery, entry["best_params"]["weights"])
            np.testing.assert_array_equal(pred["rank"], ranks["rank"])
            assert not (others == test.player_id.to_numpy()[:, None]).any()
            assert scores.loc[name, "mrr"] == pytest.approx((1 / pred["rank"]).mean())
        else:
            got = model.predict(inputs(test, task))
            if task == "regression":
                np.testing.assert_allclose(pred.predicted, got)
                assert scores.loc[name, "mae"] == pytest.approx(abs(pred.actual - got).mean())
            else:
                np.testing.assert_array_equal(pred.predicted, got)
                assert scores.loc[name, "accuracy"] == pytest.approx((pred.actual == got).mean())
