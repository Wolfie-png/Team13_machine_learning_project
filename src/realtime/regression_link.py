"""Lets the real-time code use the regression team's files.

Both the classification and the regression code have a folder called
"preprocessing", so Python would only find one of them. Adding the
regression folder to the package's search path lets it find both.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGRESSION_ROOT = PROJECT_ROOT / "src" / "regression"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(REGRESSION_ROOT))

import preprocessing

preprocessing.__path__.append(str(REGRESSION_ROOT / "preprocessing"))

from preprocessing.preprocessing_Hla1 import prepare_features
from Inference.predict_regression import INPUT_COLUMNS, MODEL_PATH, load_model, predict_adr
