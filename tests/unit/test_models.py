import joblib
import numpy as np
import pytest

from scoutiq.data.cleaning import returning
from scoutiq.features.engineering import engineer
from scoutiq.models.classification import candidates as classifiers
from scoutiq.models.regression import candidates as regressors
from scoutiq.models.scouting import fit_scaler, rank_identity, recommend
from scoutiq.pipelines.inference import effects, inputs, load_model
from scoutiq.settings import PERFORMANCE, TARGET


@pytest.mark.parametrize("task,name", [("classification", "logistic"), ("regression", "ridge")])
def test_round_trip(players, task, name, tmp_path):
    frame = returning(engineer(players))
    x = inputs(frame, task)
    is_class = task == "classification"
    y = frame.primary_position if is_class else frame[TARGET]
    model = (classifiers() if is_class else regressors())[name].fit(x, y)
    joblib.dump(model, tmp_path / f"{name}.joblib")
    restored = load_model(name, tmp_path)
    np.testing.assert_array_equal(model.predict(x), restored.predict(x))
    label = None
    if is_class:
        np.testing.assert_allclose(restored.predict_proba(x).sum(axis=1), 1)
        label = restored.classes_[0]
    else:
        assert np.isfinite(restored.predict(x)).all()
    assert effects(restored, x.head(1), x.head(1), label).eq(0).all()


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_rankings(players, metric):
    data = returning(engineer(players))
    pipe = fit_scaler(data, PERFORMANCE, "standard")
    ref = data.head(1)
    results = recommend(pipe, ref, data, {}, 5, metric)
    assert len(results) == 5 and results.distance.is_monotonic_increasing
    assert ref.player_id.iloc[0] not in results.player_id.values
    assert recommend(pipe, ref, ref, {}, 1).empty
    assert rank_identity(pipe, ref, data, {})[0, 0] == ref.player_id.iloc[0]
    with pytest.raises(ValueError):
        recommend(pipe, ref, data, dict.fromkeys(PERFORMANCE, 0))
    with pytest.raises(ValueError):
        recommend(pipe, ref, data, {"shots_p90": -1})
