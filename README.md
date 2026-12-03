# Weather Image Classification: Comparing Five CNN Architectures

Comparative study of five deep-learning architectures on a four-class weather image dataset, trained under identical conditions and compared on accuracy, latency, model size and training cost.

**Best result: 96.7 % test accuracy** with an EfficientNetB0 + ResNet50 feature-fusion model. ResNet50 alone reaches 96.2 % at half the latency.

![Confusion matrices for all five models](comparison/confusion_matrices_grid.png)

## Problem and dataset

Classify weather photographs into **fog/smog, lightning, dew and sandstorm**. Fog/smog and sandstorm are both diffuse, low-contrast scenes, so the task tests whether a model can separate visually similar atmospheric conditions.

| Item | Detail |
|---|---|
| Source | [Weather Image Recognition](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) (Bhathena, 2021, Kaggle), 4 of 11 classes kept |
| Images | 2,617 (fog/smog 850, lightning 377, dew 698, sandstorm 692) |
| Split | Stratified 70 / 15 / 15 train / validation / test, seed 42 |
| Input size | 128 x 128 RGB |
| Imbalance | Inverse-frequency class weights |

## Models

All transfer-learning models use ImageNet-pretrained, frozen backbones with a trained classifier head. Early stopping on validation loss.

| Model | Idea |
|---|---|
| Custom CNN | 3 conv blocks (32-64-128), global average pooling, dropout 0.3; about 150 k parameters, trained from scratch as the baseline |
| MobileNetV2 | Depthwise-separable convolutions, built for edge devices |
| EfficientNetB0 | Compound scaling with squeeze-and-excitation blocks |
| ResNet50 | Deep residual network with bottleneck blocks |
| Fusion (EfficientNetB0 + ResNet50) | Both backbones in parallel, pooled features concatenated, one shared classifier head |

## Results (held-out test set, 394 images)

| Model | Accuracy | F1 | Train time | Latency / image | Size |
|---|---|---|---|---|---|
| Custom CNN | 86.8 % | 0.868 | 1601 s | 24 ms | 1.4 MB |
| MobileNetV2 | 88.8 % | 0.887 | 332 s | 28 ms | 9.7 MB |
| EfficientNetB0 | 90.1 % | 0.900 | 426 s | 34 ms | 17 MB |
| ResNet50 | 96.2 % | 0.962 | 1217 s | 123 ms | 95 MB |
| **Fusion (Eff + ResNet)** | **96.7 %** | **0.967** | 1558 s | 208 ms | 117 MB |

Per-class F1 shows where the gains come from: the fusion model lifts the hardest class, sandstorm, from 0.82 (EfficientNetB0) to 0.97, and fog/smog from 0.87 to 0.95.

![Accuracy versus latency trade-off](comparison/tradeoff_scatter.png)

**Takeaway.** Transfer learning beats the from-scratch baseline by 2 to 10 points. ResNet50 gives almost all of the fusion model's accuracy at 60 % of its latency and 80 % of its size, so it is the better deployment choice unless the last 0.5 % matters. MobileNetV2 is the pick for a mobile or edge target.

## Repository layout

```
CustomCNN/        notebook, training curves, confusion matrix, metrics
MobileNetV2/      "
EfficientNetB0/   "
ResNet50/         "
Fusion/           "
comparison/       cross-model tables and figures (master_comparison.csv, overlaid_curves.png, ...)
docs/             Technical_Report.pdf: full write-up with methodology and discussion
```

Each model folder contains the training notebook, its accuracy and loss curves, a confusion matrix and a `*_summary.csv` with the full metric set.

## Running

The notebooks were written for Google Colab (free-tier GPU).

1. Download the Kaggle dataset and keep the four class folders listed above under `weather_data/dataset/`.
2. `pip install -r requirements.txt`
3. Open any notebook, set the data path in the first cells and run all. Each notebook trains one model and writes its figures and `*_summary.csv`.

## Trained models

Weights (`.keras`, 1 MB to 117 MB) are not tracked in this repository because of GitHub file limits. Every model can be re-trained from its notebook in under 30 minutes on a free Colab GPU. Weights are available on request.

## Tech stack

Python, TensorFlow / Keras, scikit-learn, pandas, Matplotlib, Seaborn, Google Colab.

## Author

Kavindu Sachintha, BSc (Hons) Data Science. Course project for the Machine Learning module, June 2026.

## License

MIT
