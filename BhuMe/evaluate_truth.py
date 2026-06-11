import geopandas as gpd
from shapely.geometry import shape
import sys

def evaluate():
    pred_path = "data/predictions.geojson"
    truth_path = "data/example_truths.geojson"
    input_path = "data/input.geojson"

    print("Loading datasets...")
    preds = gpd.read_file(pred_path)
    truths = gpd.read_file(truth_path)
    inputs = gpd.read_file(input_path)

    # Ensure plot_number is string
    preds["plot_number"] = preds["plot_number"].astype(str)
    truths["plot_number"] = truths["plot_number"].astype(str)
    inputs["plot_number"] = inputs["plot_number"].astype(str)

    print(f"\nFound {len(truths)} truth plots.")
    print("-" * 50)

    for _, truth_row in truths.iterrows():
        plot_no = truth_row["plot_number"]
        truth_geom = truth_row.geometry

        # Find in predictions
        pred_match = preds[preds["plot_number"] == plot_no]
        input_match = inputs[inputs["plot_number"] == plot_no]

        if pred_match.empty:
            print(f"Plot {plot_no}: Not found in predictions!")
            continue
            
        if input_match.empty:
            continue

        pred_geom = pred_match.iloc[0].geometry
        pred_status = pred_match.iloc[0].status
        input_geom = input_match.iloc[0].geometry

        # Calculate IoU with truth
        intersection = pred_geom.intersection(truth_geom).area
        union = pred_geom.union(truth_geom).area
        iou = intersection / union if union > 0 else 0

        # Calculate baseline IoU (original vs truth)
        base_int = input_geom.intersection(truth_geom).area
        base_union = input_geom.union(truth_geom).area
        base_iou = base_int / base_union if base_union > 0 else 0

        print(f"Plot {plot_no}:")
        print(f"  Pipeline Status: {pred_status}")
        print(f"  Original IoU : {base_iou:.4f}")
        print(f"  Final IoU    : {iou:.4f}")
        if iou > base_iou:
            print(f"  Result       : IMPROVED (+{iou - base_iou:.4f})")
        elif iou < base_iou:
            print(f"  Result       : WORSENED (-{base_iou - iou:.4f})")
        else:
            print(f"  Result       : UNCHANGED")
        print("-" * 50)

if __name__ == "__main__":
    evaluate()
