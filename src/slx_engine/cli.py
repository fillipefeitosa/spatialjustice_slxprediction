import logging
import sys
from typing import List

import typer

from swm.io import load_database
from swm.weights import create_knn_swm

from slx_engine.data import mask_districts, split_by_missing
from slx_engine.model import build_features, fit_slx, predict_hidden
from slx_engine.evaluate import report, plot_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)

app = typer.Typer(add_completion=False)


@app.command("simulate")
def simulate(
    input_geojson: str = typer.Option(
        ..., "--input", "-i", help="GeoJSON filename inside the data/ folder."
    ),
    target_col: str = typer.Option(
        ..., "--target", "-t", help="Socio-economic variable to predict."
    ),
    predictor_cols: List[str] = typer.Option(
        ..., "--predictor", "-p", help="Predictor column. Repeat flag for multiple."
    ),
    k_neighbors: int = typer.Option(4, "--k", "-k", help="Number of KNN neighbors."),
    mask_pct: float = typer.Option(
        0.20, "--mask", "-m", help="Fraction of districts to hide."
    ),
    seed: int = typer.Option(
        42, "--seed", "-s", help="Random seed for reproducibility."
    ),
):
    """
    Artificially mask a percentage of known data, fit SLX,
    and evaluate prediction accuracy (RMSE, MAE).
    """
    logger.info("SLX Engine — SIMULATE mode")

    # 1. Load
    gdf = load_database(input_geojson)

    # 2. Clean the baseline — drop rows missing target or predictors
    gdf = gdf.dropna(subset=list(predictor_cols) + [target_col]).reset_index(drop=True)
    logger.info(f"Districts after cleaning: {len(gdf)}")

    # 3. Spatial weights
    w = create_knn_swm(gdf, k=k_neighbors)
    w.transform = "r"

    # 4. Mask
    masked_idx, train_idx = mask_districts(gdf, pct=mask_pct, seed=seed)

    # 5-6. Features and target
    X_aug = build_features(gdf, w, list(predictor_cols))
    y = gdf[target_col].values.astype(float)

    # 7. Fit on training only
    model = fit_slx(X_aug, y, train_idx)

    # 8. Predict and evaluate
    y_pred = predict_hidden(model, X_aug, masked_idx)
    y_true = y[masked_idx]

    report(gdf, masked_idx, y_true, y_pred, target_col)
    plot_results(gdf, masked_idx, y_true, y_pred, target_col)


@app.command("predict")
def predict(
    input_geojson: str = typer.Option(
        ..., "--input", "-i", help="GeoJSON with real missing values in the target."
    ),
    target_col: str = typer.Option(
        ..., "--target", "-t", help="Variable containing NaN values to impute."
    ),
    predictor_cols: List[str] = typer.Option(
        ..., "--predictor", "-p", help="Predictor column. Repeat flag for multiple."
    ),
    k_neighbors: int = typer.Option(4, "--k", "-k", help="Number of KNN neighbors."),
    output_geojson: str = typer.Option(
        ..., "--output", "-o", help="Path to save the imputed GeoJSON."
    ),
):
    """
    Ingest a dataset with real missing values (NaN), fit SLX on
    the known data, impute the missing values, save the result.
    """
    logger.info("SLX Engine — PREDICT mode")

    # 1. Load
    gdf = load_database(input_geojson)

    # 2. Critical check — drop rows only if PREDICTORS are missing.
    # If predictors are missing, SLX cannot compute WX for anyone.
    # Rows with missing target stay — they are what we impute.
    gdf = gdf.dropna(subset=list(predictor_cols)).reset_index(drop=True)
    logger.info(f"Districts after predictor cleaning: {len(gdf)}")

    # 3. Split by real missingness
    predict_idx, train_idx = split_by_missing(gdf, target_col)

    if len(predict_idx) == 0:
        logger.info("No missing values found in target column. Nothing to impute.")
        raise typer.Exit()

    # 4. Weights on the ENTIRE dataset
    w = create_knn_swm(gdf, k=k_neighbors)
    w.transform = "r"

    # 5. Features for the entire dataset
    X_aug = build_features(gdf, w, list(predictor_cols))

    # 6-7. Fit using only known data
    y = gdf[target_col].values.astype(float)
    model = fit_slx(X_aug, y, train_idx)

    # 8. Predict the missing values
    y_pred = predict_hidden(model, X_aug, predict_idx)

    # 9. Imputation — inject predictions back
    gdf.loc[predict_idx, target_col] = y_pred

    # 10. Save and summarize
    gdf.to_file(output_geojson, driver="GeoJSON")
    print("=" * 60)
    print(f"  IMPUTATION COMPLETE")
    print(f"  {len(predict_idx)} districts imputed for '{target_col}'")
    print(f"  Saved to: {output_geojson}")
    print("=" * 60)


if __name__ == "__main__":
    app()
