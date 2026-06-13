import os
import sys
import time
from pathlib import Path

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import classification_report, confusion_matrix

import classify
from experiment_feature_ablation import build_v7_data


OUT_DIR = Path(ROOT_DIR) / "report" / "figures"
CONFUSION_CSV = OUT_DIR / "holdout14_confusion_matrix.csv"
CLASS_REPORT_CSV = OUT_DIR / "holdout14_classification_report.csv"
PIPELINE_PNG = OUT_DIR / "submission_pipeline.png"
RUNTIME_TXT = OUT_DIR / "class_level_validation_runtime.txt"

LABEL_ORDER = ["Negative", "Positive", "Neutral"]


def temporal_split(df, days=14):
    target_mask = df["system_direction"].isin(classify.VALID_LABEL_SET)
    trainable = df[target_mask]
    cutoff = trainable["dt"].max() - pd.Timedelta(days=days)
    train_mask = target_mask & (df["dt"] < cutoff)
    valid_mask = target_mask & (df["dt"] >= cutoff)
    return train_mask, valid_mask


def run_holdout_analysis(days=14):
    started = time.time()
    df, feature_cols = build_v7_data()
    train_mask, valid_mask = temporal_split(df, days=days)
    x_train = classify.clean_feature_frame(df.loc[train_mask, feature_cols])
    y_train = df.loc[train_mask, "system_direction"]
    x_valid = classify.clean_feature_frame(df.loc[valid_mask, feature_cols])
    y_valid = df.loc[valid_mask, "system_direction"]

    model = classify.train_model(x_train, y_train)
    if model is None:
        raise RuntimeError("Could not train the final model for class-level validation.")
    y_pred = model.predict(x_valid)

    cm = pd.DataFrame(
        confusion_matrix(y_valid, y_pred, labels=LABEL_ORDER),
        index=[f"Actual {label}" for label in LABEL_ORDER],
        columns=[f"Predicted {label}" for label in LABEL_ORDER],
    )
    report = pd.DataFrame(
        classification_report(
            y_valid,
            y_pred,
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        )
    ).transpose()
    elapsed = time.time() - started
    return cm, report, elapsed, len(x_train), len(x_valid)


def _font(size, bold=False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_pipeline():
    width, height = 1700, 520
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = _font(34, bold=True)
    box_font = _font(22, bold=True)
    small_font = _font(18)

    title = "Submission Pipeline"
    draw.text((70, 42), title, fill=(20, 37, 64), font=title_font)
    draw.text(
        (70, 86),
        "Root-level classify.py trains the model and prints exactly 24 next-day labels.",
        fill=(85, 95, 110),
        font=small_font,
    )

    boxes = [
        ("Load data", "Instructor helper\nimbalance + optional weather"),
        ("Build target", "net = down - up\n3-class label rule"),
        ("Engineer features", "Calendar, lag, rolling,\nweather, domain, V7 features"),
        ("Train model", "Median imputer\n+ tuned ExtraTrees"),
        ("Predict next day", "24 hourly rows\nsafe fallback if needed"),
        ("Print output", "Python list of\n24 valid labels"),
    ]
    x0, y0, box_w, box_h, gap = 70, 180, 230, 170, 35
    for i, (heading, body) in enumerate(boxes):
        x = x0 + i * (box_w + gap)
        draw.rounded_rectangle((x, y0, x + box_w, y0 + box_h), radius=16, fill=(241, 245, 249), outline=(148, 163, 184), width=2)
        draw.text((x + 18, y0 + 22), heading, fill=(15, 23, 42), font=box_font)
        draw.multiline_text((x + 18, y0 + 66), body, fill=(51, 65, 85), font=small_font, spacing=8)
        if i < len(boxes) - 1:
            ax = x + box_w + 6
            ay = y0 + box_h / 2
            bx = x + box_w + gap - 8
            draw.line((ax, ay, bx, ay), fill=(47, 111, 173), width=4)
            draw.polygon([(bx, ay), (bx - 16, ay - 10), (bx - 16, ay + 10)], fill=(47, 111, 173))

    img.save(PIPELINE_PNG)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cm, report, elapsed, n_train, n_valid = run_holdout_analysis(days=14)
    cm.to_csv(CONFUSION_CSV)
    report.to_csv(CLASS_REPORT_CSV)
    draw_pipeline()
    RUNTIME_TXT.write_text(
        f"holdout_days=14\ntrain_rows={n_train}\nvalid_rows={n_valid}\nseconds={elapsed:.3f}\n",
        encoding="utf-8",
    )

    print({"train_rows": n_train, "valid_rows": n_valid, "seconds": round(elapsed, 3)})
    print("\nConfusion matrix:")
    print(cm.to_string())
    print("\nClassification report:")
    print(report.to_string())
    print("\nOutputs:")
    print(CONFUSION_CSV)
    print(CLASS_REPORT_CSV)
    print(PIPELINE_PNG)


if __name__ == "__main__":
    main()
