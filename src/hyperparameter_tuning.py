from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def tune_decision_tree(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("=" * 60)
    print("DECISION TREE HYPERPARAMETER TUNING")
    print("=" * 60)

    # =========================================================
    # 1. BASE DECISION TREE
    # =========================================================

    model = DecisionTreeClassifier(
        random_state=42
    )

    # =========================================================
    # 2. PARAMETERS
    # =========================================================

    param_grid = {
        "max_depth": [10, 15, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    # =========================================================
    # 3. GRID SEARCH
    # =========================================================

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(
        X_train,
        y_train
    )

    # =========================================================
    # 4. BEST MODEL
    # =========================================================

    tuned_model = grid_search.best_estimator_

    print("\nBest Parameters:")
    print(
        grid_search.best_params_
    )

    print("\nBest Cross-Validation F1 Score:")
    print(
        f"{grid_search.best_score_:.4f}"
    )

    # =========================================================
    # 5. TEST PREDICTION
    # =========================================================

    predictions = tuned_model.predict(
        X_test
    )

    probabilities = tuned_model.predict_proba(
        X_test
    )[:, 1]

    # =========================================================
    # 6. METRICS
    # =========================================================

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    # =========================================================
    # 7. DISPLAY RESULTS
    # =========================================================

    print("\n" + "=" * 60)
    print("TUNED DECISION TREE - TEST SET")
    print("=" * 60)

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"ROC AUC  : {roc_auc:.4f}"
    )

    print("\nConfusion Matrix")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # =========================================================
    # 8. RETURN ONLY THE MODEL
    # =========================================================

    return tuned_model