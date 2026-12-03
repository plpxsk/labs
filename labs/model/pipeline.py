"""Fold-local transformations and estimator specifications."""
from itertools import product

from sklearn.cluster import FeatureAgglomeration
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from labs import config
from labs.model.features import CLINICAL, LABS

BASELINES = ("clinical", "labs", "agglomerate", "xgboost")
TRANSFORMERS = ("transformer", "transformer-baseline")
MODELS = (*BASELINES, *TRANSFORMERS)
# Report plots put the main transformer last.
PLOT_ORDER = (*BASELINES, "transformer-baseline", "transformer")


def columns(name):
    if name == "clinical":
        return CLINICAL
    if name == "xgboost":
        return CLINICAL + LABS
    return CLINICAL + [f"{lab}_flag" for lab in LABS] + LABS


def grid(name):
    if name == "xgboost":
        return list(product(config.XGBOOST_DEPTHS, config.XGBOOST_L2, config.XGBOOST_TREES))
    if name.startswith("transformer"):
        return [()]
    clusters = config.AGGLOMERATION_CLUSTERS if name == "agglomerate" else (None,)
    return list(product(config.RIDGE_C, clusters))


def build(name, params):
    if name == "xgboost":
        from xgboost import XGBClassifier
        depth, l2, trees = params
        return make_pipeline(XGBClassifier(n_estimators=trees, learning_rate=config.XGBOOST_LEARNING_RATE,
            max_depth=depth, reg_lambda=l2, random_state=0, n_jobs=1))  # The settings grid fills the cores.
    steps = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    c, clusters = params
    if clusters:
        n = len(columns(name)) - len(LABS)
        steps.append(ColumnTransformer([("clinical_flags", "passthrough", slice(0, n)),
            ("groups", FeatureAgglomeration(n_clusters=clusters), slice(n, None))]))
    return make_pipeline(*steps, LogisticRegression(C=c, max_iter=2000))
