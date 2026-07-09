import logging
import numpy as np

logger = logging.getLogger(__name__)


def mask_districts(gdf, pct=0.20, seed=42, district_col="district_name"):
    """
    Randomly hides pct% of districts.
    Their target values are set aside and never shown to the model.

    Returns (masked_idx, train_idx).
    """
    rng = np.random.default_rng(seed)
    n_mask = max(1, int(len(gdf) * pct))
    masked = rng.choice(gdf.index, size=n_mask, replace=False).tolist()
    train = [i for i in gdf.index if i not in masked]

    logger.info(
        f"Hidden (test) : {len(masked)} districts ({len(masked)/len(gdf)*100:.0f}%)"
    )
    logger.info(f"Kept (train)  : {len(train)} districts")
    logger.info(f"Hidden names  : {gdf.loc[masked, district_col].tolist()}")
    return masked, train


def split_by_missing(gdf, target_col):
    """
    Splits indices by real missingness in the target column.

    predict_idx: rows where target is NaN (the ones to impute)
    train_idx:   rows where target is known

    Used by the 'predict' command — no artificial masking,
    the missing values are genuinely absent from the data.
    """
    predict_idx = gdf[gdf[target_col].isna()].index.tolist()
    train_idx = gdf[gdf[target_col].notna()].index.tolist()

    logger.info(f"Missing (to predict) : {len(predict_idx)} districts")
    logger.info(f"Known (train)        : {len(train_idx)} districts")
    return predict_idx, train_idx
