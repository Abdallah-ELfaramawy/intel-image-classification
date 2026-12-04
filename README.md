# Scene Image Classification - Data Science Project

Ain Shams University - Faculty of Computer and Information Sciences

Classification of natural/urban scenes into 6 classes (buildings, forest, glacier, mountain, sea, street)
using a CNN built from scratch and a pre-trained EfficientNetB0.

## Dataset
[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle), 17,034 images.
The dataset is NOT stored in this repo. The script downloads it automatically with `kagglehub`.
Split: 70% train / 15% validation / 15% test (stratified).

## Run
```bash
pip install -r requirements.txt
python image_classification_project.py --kaggle_dataset puneet6060/intel-image-classification --backbone efficientnetb0 --img_size 150
```
Outputs (metrics, confusion matrices, learning curves, models) are saved in `outputs/`.

## Results (test set)
| Model | Accuracy | Macro-F1 | Train-Val gap |
|---|---|---|---|
| Scratch baseline | 83.84% | 0.8387 | 0.162 |
| Scratch improved | 85.95% | 0.8616 | 0.020 |
| EfficientNetB0 | 93.04% | 0.9314 | -0.007 |

## Team
- Add member names here
