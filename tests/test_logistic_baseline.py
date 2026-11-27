import numpy as np

from gaze_heatmap.classifier import L2LogisticRegression


def test_numpy_logistic_regression_learns_separable_fixture():
    features = np.array([[0.0], [0.1], [0.9], [1.0]])
    labels = np.array([0, 0, 1, 1])
    model = L2LogisticRegression(iterations=1000).fit(features, labels, np.ones(4))
    probabilities = model.predict_proba(features)[:, 1]
    assert probabilities[0] < 0.5 < probabilities[-1]
