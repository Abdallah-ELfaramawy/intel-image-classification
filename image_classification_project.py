"""
Data Science Project - Image Classification
Ain Shams University - Faculty of Computer and Information Sciences

Pipeline:
  1. Load dataset (folder-per-class) and print its description
  2. Preprocess: stratified train/val/test split, resize, augmentation
  3. Model A: CNN implemented from scratch (baseline, then improved version)
  4. Model B: Pre-trained backbone (MobileNetV2 / EfficientNetB0 / ResNet50)
  5. Train with train/val sets, evaluate on the held-out test set
  6. Report: accuracy, precision/recall/F1, confusion matrix, learning curves

Usage:
  pip install tensorflow scikit-learn matplotlib numpy
  python image_classification_project.py --data_dir path/to/dataset

Dataset layout expected:
  dataset/
      class_1/  img1.jpg img2.jpg ...
      class_2/  ...
"""
import argparse
import json
import os
import random
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.applications import efficientnet, mobilenet_v2, resnet
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ----------------------------------------------------------------------------
# 1) Dataset loading + description
# ----------------------------------------------------------------------------
def load_paths(data_dirs):
    """data_dirs: one or several folders, each containing one sub-folder per class.
    Several folders (e.g. seg_train + seg_test) are merged, then re-split by us."""
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    classes = sorted({d for dd in data_dirs for d in os.listdir(dd)
                      if os.path.isdir(os.path.join(dd, d))})
    paths, labels = [], []
    for dd in data_dirs:
        for c in classes:
            cdir = os.path.join(dd, c)
            if not os.path.isdir(cdir):
                continue
            for root, _, files in os.walk(cdir):
                for f in files:
                    if f.lower().endswith(IMG_EXT):
                        paths.append(os.path.join(root, f))
                        labels.append(classes.index(c))
    return np.array(paths), np.array(labels), classes


def describe_dataset(paths, labels, classes, out_dir):
    counts = Counter(labels.tolist())
    print("=" * 60)
    print(f"Total images : {len(paths)}")
    print(f"Num classes  : {len(classes)}")
    for i, c in enumerate(classes):
        print(f"  {c:<25} {counts[i]:>6}")
    if len(paths) < 5000:
        print("WARNING: project requires at least 5000 images!")
    print("=" * 60)

    plt.figure(figsize=(8, 4))
    plt.bar(classes, [counts[i] for i in range(len(classes))])
    plt.xticks(rotation=45, ha="right")
    plt.title("Class distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "class_distribution.png"), dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# 2) Preprocessing: split + tf.data pipeline
# ----------------------------------------------------------------------------
def split_data(paths, labels, val_size=0.15, test_size=0.15):
    p_tmp, p_test, y_tmp, y_test = train_test_split(
        paths, labels, test_size=test_size, stratify=labels, random_state=SEED)
    rel_val = val_size / (1 - test_size)
    p_train, p_val, y_train, y_val = train_test_split(
        p_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=SEED)
    print(f"Train: {len(p_train)} | Val: {len(p_val)} | Test: {len(p_test)}")
    return (p_train, y_train), (p_val, y_val), (p_test, y_test)


def make_dataset(paths, labels, img_size, batch_size, training):
    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, img_size)
        img.set_shape((*img_size, 3))
        return tf.cast(img, tf.float32), label  # raw 0-255 values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def augmentation_block():
    # Only active during training (Keras disables these layers at inference)
    return models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")


# ----------------------------------------------------------------------------
# 3) Model A: CNN from scratch
# ----------------------------------------------------------------------------
def build_scratch_baseline(input_shape, num_classes):
    """Simple CNN, no regularization (used as the 'before' model)."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="scratch_baseline")


def build_scratch_improved(input_shape, num_classes, l2=1e-4):
    """Improved CNN: augmentation + BatchNorm + L2 + Dropout + GAP."""
    reg = regularizers.l2(l2)

    def block(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        return layers.Dropout(0.25)(x)

    inp = layers.Input(shape=input_shape)
    x = augmentation_block()(inp)
    x = layers.Rescaling(1.0 / 255)(x)
    for f in (32, 64, 128, 256):
        x = block(x, f)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inp, out, name="scratch_improved")


# ----------------------------------------------------------------------------
# 4) Model B: pre-trained MobileNetV2
# ----------------------------------------------------------------------------
BACKBONES = {
    "mobilenetv2": (MobileNetV2, mobilenet_v2.preprocess_input),
    "efficientnetb0": (EfficientNetB0, efficientnet.preprocess_input),
    "resnet50": (ResNet50, resnet.preprocess_input),
}


def build_pretrained(input_shape, num_classes, backbone="mobilenetv2"):
    ctor, prep = BACKBONES[backbone]
    base = ctor(input_shape=input_shape, include_top=False, weights="imagenet")
    base.trainable = False  # phase 1: feature extractor only

    inp = layers.Input(shape=input_shape)
    x = augmentation_block()(inp)
    x = layers.Lambda(prep, name="backbone_preprocess")(x)
    x = base(x, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inp, out, name=f"{backbone}_transfer"), base


def unfreeze_top_layers(base, n_layers=30):
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:  # never train BatchNorm statistics when fine-tuning
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


# ----------------------------------------------------------------------------
# 5) Training / evaluation helpers
# ----------------------------------------------------------------------------
def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def get_callbacks():
    return [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]


def merge_history(h1, h2=None):
    hist = {k: list(v) for k, v in h1.history.items()}
    if h2 is not None:
        for k, v in h2.history.items():
            hist[k] += list(v)
    return hist


def plot_history(hist, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["loss"], label="train")
    ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title(f"{title} - Loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(hist["accuracy"], label="train")
    ax[1].plot(hist["val_accuracy"], label="val")
    ax[1].set_title(f"{title} - Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(max(5, len(classes)), max(4, len(classes) * 0.8)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def evaluate_model(model, test_ds, y_test, classes, name, out_dir):
    probs = model.predict(test_ds, verbose=0)
    y_pred = probs.argmax(axis=1)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\n===== {name} : TEST RESULTS =====")
    print(f"Accuracy : {acc:.4f}   Macro-F1 : {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion(cm, classes, f"{name} - Confusion Matrix",
                   os.path.join(out_dir, f"{name}_confusion_matrix.png"))
    return {"accuracy": float(acc), "macro_f1": float(f1)}


def train_and_eval(model, name, train_ds, val_ds, test_ds, y_test, classes,
                   out_dir, epochs, lr, base=None, ft_epochs=0, ft_lr=1e-5):
    print(f"\n########## Training {name} ##########")
    compile_model(model, lr)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                   callbacks=get_callbacks(), verbose=2)
    h2 = None
    if base is not None and ft_epochs > 0:
        print(f"--- Fine-tuning {name} ---")
        unfreeze_top_layers(base)
        compile_model(model, ft_lr)  # much lower LR for fine-tuning
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs,
                       callbacks=get_callbacks(), verbose=2)
    hist = merge_history(h1, h2)
    plot_history(hist, name, os.path.join(out_dir, f"{name}_history.png"))

    # Over/under-fitting check
    gap = hist["accuracy"][-1] - hist["val_accuracy"][-1]
    print(f"[{name}] final train acc={hist['accuracy'][-1]:.4f} "
          f"val acc={hist['val_accuracy'][-1]:.4f} gap={gap:.4f}")
    if gap > 0.10:
        print("  -> Possible OVERFITTING (train >> val). Add regularization/augmentation.")
    elif hist["accuracy"][-1] < 0.70 and hist["val_accuracy"][-1] < 0.70:
        print("  -> Possible UNDERFITTING (both low). Increase capacity/epochs.")
    else:
        print("  -> Fit looks reasonable.")

    results = evaluate_model(model, test_ds, y_test, classes, name, out_dir)
    results["train_val_gap"] = float(gap)
    model.save(os.path.join(out_dir, f"{name}.keras"))
    return results


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", nargs="+", default=None,
                    help="one or more folders, each with one sub-folder per class")
    ap.add_argument("--kaggle_dataset", default=None,
                    help="e.g. puneet6060/intel-image-classification (downloads via kagglehub)")
    ap.add_argument("--backbone", default="mobilenetv2", choices=list(BACKBONES))
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--img_size", type=int, default=160)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ft_epochs", type=int, default=10)
    args = ap.parse_args()

    set_seed()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.kaggle_dataset:
        import kagglehub  # pip install kagglehub
        root = kagglehub.dataset_download(args.kaggle_dataset)
        print("Downloaded to:", root)
        # Intel Image Classification layout:
        tr = os.path.join(root, "seg_train", "seg_train")
        te = os.path.join(root, "seg_test", "seg_test")
        args.data_dir = [tr, te] if os.path.isdir(tr) else [root]
    if not args.data_dir:
        raise SystemExit("Provide --data_dir or --kaggle_dataset")
    img_size = (args.img_size, args.img_size)
    input_shape = (*img_size, 3)

    paths, labels, classes = load_paths(args.data_dir)
    describe_dataset(paths, labels, classes, args.out_dir)
    (p_tr, y_tr), (p_va, y_va), (p_te, y_te) = split_data(paths, labels)

    train_ds = make_dataset(p_tr, y_tr, img_size, args.batch_size, training=True)
    val_ds = make_dataset(p_va, y_va, img_size, args.batch_size, training=False)
    test_ds = make_dataset(p_te, y_te, img_size, args.batch_size, training=False)
    n = len(classes)

    all_results = {}

    # Model A1: scratch baseline
    m = build_scratch_baseline(input_shape, n)
    m.summary()
    all_results["scratch_baseline"] = train_and_eval(
        m, "scratch_baseline", train_ds, val_ds, test_ds, y_te, classes,
        args.out_dir, args.epochs, 1e-3)

    # Model A2: scratch improved (after modifying the layers)
    m = build_scratch_improved(input_shape, n)
    m.summary()
    all_results["scratch_improved"] = train_and_eval(
        m, "scratch_improved", train_ds, val_ds, test_ds, y_te, classes,
        args.out_dir, args.epochs, 1e-3)

    # Model B: pre-trained MobileNetV2
    m, base = build_pretrained(input_shape, n, args.backbone)
    m.summary()
    pre_name = f"{args.backbone}_transfer"
    all_results[pre_name] = train_and_eval(
        m, pre_name, train_ds, val_ds, test_ds, y_te, classes,
        args.out_dir, args.epochs, 1e-3, base=base, ft_epochs=args.ft_epochs)

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n================ FINAL COMPARISON (test set) ================")
    for k, v in all_results.items():
        print(f"{k:<24} acc={v['accuracy']:.4f}  macro-F1={v['macro_f1']:.4f}  "
              f"train-val gap={v['train_val_gap']:.4f}")


if __name__ == "__main__":
    main()
