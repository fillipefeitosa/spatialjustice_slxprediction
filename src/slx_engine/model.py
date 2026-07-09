import numpy as np
import statsmodels.api as sm


def build_features(gdf, w, predictor_cols):
    """
    Builds the augmented SLX feature matrix [X | WX].

    X:  each district's own predictor values
    WX: weighted average of each neighbor's predictor values

    WX uses observable predictors only, so it is computable even
    for districts whose target value is hidden or missing.
    """
    X = gdf[predictor_cols].values.astype(float)
    W_dense = w.sparse.toarray()
    WX = W_dense @ X
    return np.hstack([X, WX])


def fit_slx(X_aug, y, train_idx):
    """
    Fits target = intercept + Xβ + WXθ using ONLY training districts.
    Hidden/missing districts are completely excluded from fitting.
    """
    X_train = sm.add_constant(X_aug[train_idx])
    y_train = y[train_idx]
    return sm.OLS(y_train, X_train).fit()


def predict_hidden(model, X_aug, masked_idx):
    """
    Applies the fitted formula to hidden districts' features.
    Their target value was never seen — this is a genuine prediction.
    """
    X_masked = sm.add_constant(X_aug, has_constant="add")[masked_idx]
    return model.predict(X_masked)
