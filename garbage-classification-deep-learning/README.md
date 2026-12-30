# Garbage Classification with Deep Learning

A six-class image classification project for waste sorting, using a custom CNN and transfer learning with MobileNetV2 and EfficientNetB0. The project documents the complete experimental workflow, including data analysis, debugging, controlled model optimization, model selection, held-out test evaluation and model export.

## Results at a glance

**Best model: EfficientNetB0 Feature Extraction**

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| Accuracy | 84.70% | 83.64% |
| Macro precision | 0.8488 | 0.8377 |
| Macro recall | 0.8225 | 0.8099 |
| Macro F1 | 0.8314 | 0.8170 |
| Weighted F1 | 0.8452 | 0.8351 |
| Loss | 0.4107 | 0.5230 |

The final model correctly classified **317 of 379 test images**. Model selection was based on validation macro F1 because the dataset is imbalanced. The test set was reserved for final evaluation. The results are from one experimental run, not a multi-seed estimate.

## Dataset

- [Garbage Classification – Kaggle](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
- Original project: [TrashNet](https://github.com/garythung/trashnet)
- 2,527 original images; 2,524 images after excluding three conflicting duplicates.
- Original image shape: 384 × 512 × 3; resized proportionally to 96 × 128 × 3 (height × width × channels).
- RGB pixel values normalized to [0, 1].
- Stratified 70/15/15 split, using random_state=42.

| Class | Clean images |
| --- | ---: |
| cardboard | 403 |
| glass | 500 |
| metal | 409 |
| paper | 594 |
| plastic | 481 |
| trash | 137 |
| **Total** | **2,524** |

| Subset | Images |
| --- | ---: |
| Train | 1,766 |
| Validation | 379 |
| Test | 379 |

The raw dataset is not bundled. Refer to its original sources and applicable terms before downloading or redistributing it. Existing notebook outputs include illustrative images.

## Experimental approach

1. Check unreadable images, dimensions, class distribution and duplicate file hashes.
2. Resolve conflicting duplicate labels, encode classes and check that file paths do not overlap across splits.
3. Build a TensorFlow input pipeline and apply training-only data augmentation.
4. Train a baseline custom CNN using three convolution blocks.
5. Diagnose poor learning using a balanced 60-image overfitting test and compare training/inference behavior.
6. Run controlled experiments for batch normalization, class weighting, augmentation, learning rate, pooling and dropout.
7. Compare frozen ImageNet-pretrained MobileNetV2 and EfficientNetB0 backbones and partial fine-tuning.
8. Select the best checkpoint using validation performance and evaluate the selected model on the held-out test set.
9. Export the model, metadata and experiment results; reload and verify predictions.

### Model comparison

| Model | Validation accuracy | Macro F1 |
| --- | ---: | ---: |
| Baseline CNN | 28.50% | 0.2632 |
| Optimized custom CNN | 73.88% | 0.7060 |
| MobileNetV2 Feature Extraction | 81.53% | 0.7687 |
| MobileNetV2 Fine-Tuning | 82.85% | 0.7848 |
| **EfficientNetB0 Feature Extraction** | **84.70%** | **0.8314** |
| EfficientNetB0 Fine-Tuning | 83.11% | 0.8116 |

All 13 experiments are recorded in [experiment_results.csv](results/experiment_results.csv). The optimized CNN uses data augmentation, dropout 0.3, learning rate 0.001 and Flatten, without batch normalization or class weights.

![Validation model comparison](images/model_comparison.png)

![Transfer learning comparison](images/transfer_learning_comparison.png)

### Final test evaluation

![Test confusion matrix](images/confusion_matrix.png)

The test set contains 379 images. Cardboard has the highest class recall (93.33%); trash has the lowest (57.14%, 12 of 21). Several errors occur between paper/cardboard and glass/metal/plastic.

![Validation and test performance](images/validation_test_comparison.png)

### Example prediction

An externally supplied metal image was correctly classified as metal with a softmax score of 99.95%. This is a single demonstration, not an estimate of real-world accuracy or calibrated confidence.

![Example metal prediction](images/sample_prediction.png)

## Repository structure

```text
garbage-classification-deep-learning/
├── README.md
├── requirements.txt
├── .gitignore
├── predict.py
├── notebooks/
│   └── garbage_classification.ipynb
├── models/
│   ├── garbage_classifier.keras
│   └── model_metadata.json
├── results/
│   ├── experiment_results.csv
│   ├── test_metrics.csv
│   ├── test_confusion_matrix.csv
│   └── validation_test_comparison.csv
└── images/
    ├── model_comparison.png
    ├── confusion_matrix.png
    ├── sample_prediction.png
    ├── validation_test_comparison.png
    └── transfer_learning_comparison.png
```

## Run inference

The final model is included; training is not required for single-image prediction. The recorded environment used TensorFlow 2.22.0 and Keras 3.15.1. Install compatible dependencies in a Python virtual environment:

```bash
python -m pip install -r requirements.txt
python predict.py path/to/image.jpg
```

The script reads model metadata, converts the image to RGB, resizes it using OpenCV INTER_AREA, normalizes the pixels and prints the predicted class and scores. The exported model handles EfficientNet's additional input scaling internally.

The packaged inference script follows the notebook's preprocessing; it has been syntax-checked, but has not been executed in a fresh TensorFlow environment.

## Reproduce the experiments in Google Colab

The [notebook](notebooks/garbage_classification.ipynb) is preserved as the original experimental record, including saved outputs and Google Drive-specific paths. It is not a standalone, clean-run training pipeline.

1. Open the notebook in Google Colab and enable a GPU runtime.
2. Download the Kaggle dataset. The notebook contains commented-out KaggleHub download and copy commands; enable or adapt them if the dataset is not already on Drive.
3. Mount Drive and set the dataset path to the directory containing the six class subdirectories. The original notebook used:
   `/content/drive/MyDrive/GarbageClassification/Garbage classification/Garbage classification`.
4. Run preprocessing and training sections in sequence, reviewing model output paths first. Rerunning training can overwrite experiment checkpoints and CSV files; use a separate experiment directory to preserve published results.
5. The notebook's final split-saving cells write train.csv, validation.csv and test.csv to Drive. These split manifests were saved and verified by the author but were not supplied with the exported model ZIP, so they are not included here. To reproduce the exact original split, use the saved manifests rather than regenerating them from a possibly changed file order.

The notebook uses Google Colab-specific utilities, which are not required for local inference. Random seeds improve reproducibility but do not guarantee identical results across environments.

## Limitations and future work

- Relatively small and imbalanced dataset; trash has limited support.
- Only exact file duplicates were checked; near-duplicate contamination was not exhaustively audited.
- Experiments were not repeated across multiple random seeds.
- Real-world lighting, backgrounds and camera variability were not comprehensively evaluated.
- Future work: collect more diverse data, evaluate calibration and class-level robustness, explore Grad-CAM, and develop an interactive waste sorting application.

## Technologies

Python · TensorFlow / Keras · OpenCV · NumPy · pandas · scikit-learn · Matplotlib · Seaborn · Google Colab
