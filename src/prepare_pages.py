import json
import sys
from pathlib import Path

import joblib
import tensorflow as tf
import tensorflowjs as tfjs


SOURCE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(sys.argv[1]).resolve()

model = tf.keras.models.load_model(SOURCE_DIR / "2model.h5", compile=False)
tfjs.converters.save_keras_model(model, str(OUTPUT_DIR / "model"))

data_scaler = joblib.load(SOURCE_DIR / "2scaler_data.sav")
target_scaler = joblib.load(SOURCE_DIR / "2scaler_target.sav")

scalers = {
    "data": {
        "scale": data_scaler.scale_.tolist(),
        "min": data_scaler.min_.tolist(),
    },
    "target": {
        "scale": target_scaler.scale_.tolist(),
        "min": target_scaler.min_.tolist(),
    },
}

(OUTPUT_DIR / "scalers.json").write_text(json.dumps(scalers), encoding="utf-8")
