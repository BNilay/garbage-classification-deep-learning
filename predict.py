"""Classify a single image with the bundled waste classifier."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    model_dir = ROOT / "models"
    metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Could not read image: {args.image}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(
        image,
        (metadata["image_width"], metadata["image_height"]),
        interpolation=cv2.INTER_AREA,
    )
    batch = np.expand_dims(image.astype(np.float32) / 255.0, axis=0)

    model = tf.keras.models.load_model(model_dir / metadata["model_file"], compile=False)
    probabilities = model.predict(batch, verbose=0)[0]
    classes = metadata["classes"]
    if len(probabilities) != len(classes):
        raise ValueError("Model output and metadata class count do not match.")

    order = np.argsort(probabilities)[::-1]
    top = int(order[0])
    print(f"Prediction: {classes[top]} ({probabilities[top]:.2%} softmax score)")
    print("Class scores:")
    for idx in order:
        print(f"  {classes[idx]}: {probabilities[idx]:.2%}")


if __name__ == "__main__":
    main()
