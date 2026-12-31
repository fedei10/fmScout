from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from scoutiq.features.preprocessing import pipeline
from scoutiq.features.selection import predictors
from scoutiq.settings import TRAIN


def candidates() -> dict:
    """Compare majority prediction, scaled logistic regression and a forest."""
    cols = predictors("classification")
    return {
        "dummy": pipeline(cols, DummyClassifier(strategy="most_frequent"), False),
        "logistic": pipeline(
            cols, LogisticRegression(max_iter=2000, random_state=TRAIN.seed), True
        ),
        "forest_classifier": pipeline(cols, RandomForestClassifier(random_state=TRAIN.seed), False),
    }
