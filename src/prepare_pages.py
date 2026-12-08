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


def normalize_keras_config(value):
    if isinstance(value, dict):
        if value.get("class_name") == "DTypePolicy":
            return value["config"]["name"]
        if value.get("class_name") == "InputLayer":
            layer_config = value.get("config", {})
            if "batch_shape" in layer_config:
                layer_config["batch_input_shape"] = layer_config.pop("batch_shape")
        for key, child in list(value.items()):
            value[key] = normalize_keras_config(child)
    elif isinstance(value, list):
        return [normalize_keras_config(child) for child in value]
    return value


with tempfile.TemporaryDirectory() as temp_dir:
    compatible_model_path = Path(temp_dir) / "model.h5"
    shutil.copy2(SOURCE_DIR / "2model.h5", compatible_model_path)

    with h5py.File(compatible_model_path, "r+") as model_file:
        model_config = normalize_keras_config(json.loads(model_file.attrs["model_config"]))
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
