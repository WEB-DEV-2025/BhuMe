import argparse
import logging
import sys
import geopandas as gpd
import numpy as np

from src.triage import PlotTriage
from src.alignment import AlignmentEngine
from src.calibration import ConfidenceCalibrator

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Exact output schema required by the scoring rubric (Task.md §4.2)
OUTPUT_COLUMNS = ["plot_number", "status", "confidence", "method_note", "geometry"]

def parse_args():
    parser = argparse.ArgumentParser(description="Land Plot Alignment Pipeline")
    parser.add_argument("--input", required=True, help="Path to input GeoJSON file (EPSG:4326)")
    parser.add_argument("--boundaries", required=True, help="Path to boundaries GeoTIFF raster")
    parser.add_argument("--imagery", required=True, help="Path to imagery GeoTIFF raster")
    parser.add_argument("--output", required=True, help="Path to write predicted GeoJSON output")
    parser.add_argument("--search-radius", type=float, default=15.0, help="Search radius in meters (default: 15.0)")
    parser.add_argument("--area-low", type=float, default=0.85, help="Lower bound of legal area ratio (default: 0.85)")
    parser.add_argument("--area-high", type=float, default=1.15, help="Upper bound of legal area ratio (default: 1.15)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    logger.info("Loading input vector data: %s", args.input)
    try:
        gdf = gpd.read_file(args.input)
    except Exception as e:
        logger.error("Error loading input GeoJSON: %s", e)
        sys.exit(1)
        
    if gdf.empty:
        logger.error("Input GeoJSON is empty.")
        sys.exit(1)
    
    logger.info("Loaded %d features.", len(gdf))
        
    # Standardize input CRS to EPSG:4326
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        logger.info("Reprojecting input from EPSG:%s to EPSG:4326", gdf.crs.to_epsg())
        gdf = gdf.to_crs(epsg=4326)
        
    # Find the plot number column dynamically
    plot_no_keys = ["plot_number", "plot_no", "plotnumber", "plotno", "id", "objectid", "fid"]
    plot_col = next((c for c in gdf.columns if c.lower() in plot_no_keys), None)
    if plot_col:
        logger.info("Using column '%s' for plot numbers.", plot_col)
    else:
        logger.warning("Could not identify plot number column. Using sequential indices.")
        gdf["temp_plot_id"] = [f"PLOT_{i}" for i in range(len(gdf))]
        plot_col = "temp_plot_id"
        
    triage = PlotTriage(area_ratio_bounds=(args.area_low, args.area_high))
    engine = AlignmentEngine(search_radius_m=args.search_radius)
    calibrator = ConfidenceCalibrator()
    
    raw_results = []
    shiftable_confidences = []
    
    logger.info("Pass 1: Running Triage and calculating initial Shifts & Confidences...")
    for idx, row in gdf.iterrows():
        geom = row.geometry
        plot_num = str(row[plot_col])
        properties = row.drop("geometry").to_dict()
        
        # Step 1.2: Check Legal Area Ratio
        area_ok, ratio, area_msg = triage.verify_area_ratio(geom, properties)
        if not area_ok:
            raw_results.append({
                "plot_number": plot_num,
                "status": "flagged",
                "confidence": 0.0,
                "method_note": f"Area mismatch (ratio: {ratio:.3f})",
                "geometry": geom
            })
            continue
            
        # Step 1.3: Check Baseline Edge Score
        is_aligned, base_score, edge_msg = triage.check_baseline_alignment(geom, args.boundaries, args.search_radius)
        if is_aligned:
            raw_results.append({
                "plot_number": plot_num,
                "status": "flagged",
                "confidence": 1.0,
                "method_note": f"Baseline aligns with visible boundaries ({edge_msg})",
                "geometry": geom
            })
            continue
            
        # Step 2: Alignment Engine (Template Matching)
        try:
            shifted_geom, dX_m, dY_m, match_score, baseline_score = engine.align_plot(geom, args.boundaries)
        except Exception as e:
            logger.warning("Alignment failed for plot %s: %s", plot_num, e)
            raw_results.append({
                "plot_number": plot_num,
                "status": "flagged",
                "confidence": 0.0,
                "method_note": f"Alignment failure: {str(e)}",
                "geometry": geom
            })
            continue
            
        # Step 3: Compute raw confidence
        try:
            conf, pre, post, canopy = calibrator.calculate_confidence(
                geom, shifted_geom, args.boundaries, args.imagery
            )
        except Exception as e:
            logger.warning("Calibration failed for plot %s: %s", plot_num, e)
            raw_results.append({
                "plot_number": plot_num,
                "status": "flagged",
                "confidence": 0.0,
                "method_note": f"Calibration failure: {str(e)}",
                "geometry": geom
            })
            continue
            
        raw_results.append({
            "plot_number": plot_num,
            "status": "candidate",
            "confidence": conf,
            "pre_overlap": pre,
            "post_overlap": post,
            "canopy_density": canopy,
            "original_geometry": geom,
            "geometry": shifted_geom,
            "shift_msg": f"Shifted dX: {dX_m:.2f}m, dY: {dY_m:.2f}m"
        })
        if conf > 0.0:
            shiftable_confidences.append(conf)
            
    # Step 3.3 (Platinum Tier): Calculate dynamic relative threshold
    # Instead of an absolute 0.2, use the 20th percentile of positive confidences across this village,
    # or default to 0.2 if not enough samples.
    if len(shiftable_confidences) >= 5:
        dynamic_threshold = float(np.percentile(shiftable_confidences, 20))
        # Clamp dynamic threshold to reasonable bounds to maintain absolute safety rails
        dynamic_threshold = max(0.1, min(0.3, dynamic_threshold))
        logger.info("Dynamic Village Confidence Threshold: %.3f", dynamic_threshold)
    else:
        dynamic_threshold = 0.2
        logger.info("Using default baseline confidence threshold: %.3f", dynamic_threshold)
        
    # Pass 2: Evaluate candidates against dynamic threshold and generate final output
    logger.info("Pass 2: Applying dynamic threshold restraint and filtering final corrections...")
    final_features = []
    
    for res in raw_results:
        if res["status"] != "candidate":
            # Already flagged in Pass 1 — emit only the schema columns
            final_features.append({
                "plot_number": res["plot_number"],
                "status": res["status"],
                "confidence": res["confidence"],
                "method_note": res["method_note"],
                "geometry": res["geometry"]
            })
            continue
            
        conf = res["confidence"]
        if conf < dynamic_threshold:
            # Revert the shift — use original geometry
            final_features.append({
                "plot_number": res["plot_number"],
                "status": "flagged",
                "confidence": conf,
                "method_note": f"Reverted: Confidence {conf:.3f} below village threshold {dynamic_threshold:.3f} (Pre: {res['pre_overlap']:.3f}, Post: {res['post_overlap']:.3f}, Canopy: {res['canopy_density']:.3f})",
                "geometry": res["original_geometry"]
            })
        else:
            final_features.append({
                "plot_number": res["plot_number"],
                "status": "corrected",
                "confidence": conf,
                "method_note": f"Aligned successfully: {res['shift_msg']} (Pre: {res['pre_overlap']:.3f}, Post: {res['post_overlap']:.3f}, Canopy: {res['canopy_density']:.3f})",
                "geometry": res["geometry"]
            })
            
    # Enforce exact output schema (Task.md §4.2) — strip any internal-only columns
    out_gdf = gpd.GeoDataFrame(final_features, crs="EPSG:4326")
    out_gdf["plot_number"] = out_gdf["plot_number"].astype(str)
    out_gdf["confidence"] = out_gdf["confidence"].astype(float)
    out_gdf = out_gdf[OUTPUT_COLUMNS]
    
    # Summary statistics
    n_corrected = (out_gdf["status"] == "corrected").sum()
    n_flagged = (out_gdf["status"] == "flagged").sum()
    logger.info("Summary: %d corrected, %d flagged, %d total", n_corrected, n_flagged, len(out_gdf))
    
    logger.info("Writing prediction GeoJSON to: %s", args.output)
    try:
        out_gdf.to_file(args.output, driver="GeoJSON")
        logger.info("Success! Process complete.")
    except Exception as e:
        logger.error("Error writing output GeoJSON: %s", e)
        sys.exit(1)

if __name__ == "__main__":
    main()
