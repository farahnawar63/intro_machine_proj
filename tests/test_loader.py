
from src.regression.regression_models import prepare_data


def test_prepare_data():
    X_train, X_test, y_train, y_test, cv = prepare_data()

    # Training and testing data must not be empty
    assert len(X_train) > 0
    assert len(X_test) > 0

    # Features and target must have matching row counts
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    # Train/test split should be approximately 80/20
    total_rows = len(X_train) + len(X_test)
    test_ratio = len(X_test) / total_rows
    assert abs(test_ratio - 0.20) < 0.01

    # Cross-validation must have 5 folds
    assert cv.get_n_splits() == 5

    # Target must not contain missing values
    assert y_train.notna().all()
    assert y_test.notna().all()
