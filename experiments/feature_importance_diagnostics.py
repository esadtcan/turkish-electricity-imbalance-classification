import os
import sys
from pathlib import Path

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import classify
from experiment_feature_ablation import FEATURE_GROUPS, build_v7_data


OUT_DIR = Path(ROOT_DIR) / "report" / "figures"
TOP_FEATURES_CSV = OUT_DIR / "feature_importance_top20.csv"
GROUP_IMPORTANCE_CSV = OUT_DIR / "feature_importance_by_block.csv"
GROUP_IMPORTANCE_PNG = OUT_DIR / "feature_importance_by_block.png"


DISPLAY_NAMES = {
    "calendar": "Calendar",
    "lag": "Lag",
    "rolling": "Rolling",
    "same_hour": "Same-hour",
    "domain": "Domain",
    "weather": "Weather",
    "paa": "PAA",
    "sax": "SAX-like",
    "spectral": "Spectral",
    "interval": "TSBF interval",
    "acf": "ACF",
    "distribution": "Distribution",
    "haar": "Haar-style",
    "unassigned": "Other",
}


def assign_group(feature_name):
    for group_name, prefixes in FEATURE_GROUPS.items():
        if any(feature_name == prefix or feature_name.startswith(prefix) for prefix in prefixes):
            return group_name
    return "unassigned"


def fit_final_model():
    df, feature_cols = build_v7_data()
    target_mask = df["system_direction"].isin(classify.VALID_LABEL_SET)
    train_X = classify.clean_feature_frame(df.loc[target_mask, feature_cols])
    train_y = df.loc[target_mask, "system_direction"]
    model = classify.train_model(train_X, train_y)
    if model is None:
        raise RuntimeError("Could not fit final ExtraTrees model.")
    return model, feature_cols, train_X, train_y


def compute_importance_tables(model, feature_cols):
    importances = np.asarray(model.named_steps["classifier"].feature_importances_, dtype=float)
    top = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "group": [assign_group(col) for col in feature_cols],
                "importance": importances,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    top["rank"] = np.arange(1, len(top) + 1)
    top["group"] = top["group"].map(DISPLAY_NAMES)

    grouped = (
        top.groupby("group", as_index=False)
        .agg(total_importance=("importance", "sum"), feature_count=("feature", "count"))
        .sort_values("total_importance", ascending=False)
        .reset_index(drop=True)
    )
    grouped["importance_share"] = grouped["total_importance"] / grouped["total_importance"].sum()
    grouped["avg_importance_per_feature"] = grouped["total_importance"] / grouped["feature_count"]
    return top, grouped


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


def draw_group_bar_chart(grouped):
    data = grouped.sort_values("total_importance", ascending=True).tail(12).copy()
    width, height = 1500, 880
    margin_l, margin_r, margin_t, margin_b = 360, 120, 120, 120
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    row_h = plot_h / len(data)
    max_value = float(data["total_importance"].max())

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = _font(36, bold=True)
    label_font = _font(24)
    small_font = _font(21)

    draw.text((margin_l, 40), "Feature Importance by Block", fill=(20, 37, 64), font=title_font)
    draw.text(
        (margin_l, 84),
        "ExtraTrees impurity-based importance, grouped over the final V7 feature set",
        fill=(80, 90, 105),
        font=small_font,
    )

    axis_x = margin_l
    axis_y = height - margin_b
    draw.line((axis_x, margin_t, axis_x, axis_y), fill=(180, 190, 200), width=2)
    draw.line((axis_x, axis_y, width - margin_r, axis_y), fill=(180, 190, 200), width=2)

    bar_color = (47, 111, 173)
    for i, row in enumerate(data.itertuples(index=False)):
        y_mid = margin_t + i * row_h + row_h / 2
        bar_h = min(42, row_h * 0.58)
        bar_w = 0 if max_value == 0 else plot_w * float(row.total_importance) / max_value
        y0 = y_mid - bar_h / 2
        y1 = y_mid + bar_h / 2
        draw.text((36, y_mid - 14), str(row.group), fill=(30, 41, 59), font=label_font)
        draw.rounded_rectangle((axis_x, y0, axis_x + bar_w, y1), radius=8, fill=bar_color)
        value = f"{row.importance_share * 100:.1f}%"
        draw.text((axis_x + bar_w + 16, y_mid - 12), value, fill=(30, 41, 59), font=small_font)

    for tick in np.linspace(0, max_value, 5):
        x = axis_x + (plot_w * tick / max_value if max_value else 0)
        draw.line((x, axis_y, x, axis_y + 8), fill=(140, 150, 160), width=2)
        draw.text((x - 28, axis_y + 16), f"{tick:.2f}", fill=(90, 100, 115), font=small_font)

    img.save(GROUP_IMPORTANCE_PNG)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, feature_cols, train_X, train_y = fit_final_model()
    top, grouped = compute_importance_tables(model, feature_cols)

    top.head(20).to_csv(TOP_FEATURES_CSV, index=False)
    grouped.to_csv(GROUP_IMPORTANCE_CSV, index=False)
    draw_group_bar_chart(grouped)

    print(
        {
            "rows": len(train_X),
            "features": len(feature_cols),
            "classes": train_y.value_counts().to_dict(),
            "top_features_csv": str(TOP_FEATURES_CSV),
            "group_importance_csv": str(GROUP_IMPORTANCE_CSV),
            "group_importance_png": str(GROUP_IMPORTANCE_PNG),
        }
    )
    print("\nTop 20 features:")
    print(top.head(20).to_string(index=False))
    print("\nFeature importance by block:")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
