from app.services.model_loader import MODEL


def test_model_loaded():
    assert MODEL is not None