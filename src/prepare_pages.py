import json
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import joblib
import tensorflow as tf
import tensorflowjs as tfjs


SOURCE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(sys.argv[1]).resolve()

with tempfile.TemporaryDirectory() as temp_dir:
    compatible_model_path = Path(temp_dir) / "model.h5"
    shutil.copy2(SOURCE_DIR / "2model.h5", compatible_model_path)

    with h5py.File(compatible_model_path, "r+") as model_file:
        model_config = json.loads(model_file.attrs["model_config"])
        for layer in model_config["config"]["layers"]:
            layer_config = layer.get("config", {})
            if layer.get("class_name") == "InputLayer" and "batch_shape" in layer_config:
                layer_config["batch_input_shape"] = layer_config.pop("batch_shape")
        model_file.attrs["model_config"] = json.dumps(model_config)

    model = tf.keras.models.load_model(compatible_model_path, compile=False)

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
