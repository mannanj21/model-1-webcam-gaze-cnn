from gaze_heatmap.demo import PAGE


def test_demo_labels_research_only_and_uses_prediction_endpoint():
    assert "not a clinical tool" in PAGE
    assert "/classifier/predict" in PAGE
    assert "/classifier/preview-maps" in PAGE
