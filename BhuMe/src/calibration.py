import numpy as np
from rasterio.features import rasterize
from src.utils import patch_for_plot

def compute_boundary_overlap(polygon, boundaries_raster_path: str) -> float:
    """
    Computes the average edge intensity along the polygon boundary.
    """
    patch, local_transform, proj_polygon, _ = patch_for_plot(polygon, boundaries_raster_path, search_radius_m=5.0)
    edge_band = patch[0] if patch.ndim == 3 else patch
    
    boundary_line = proj_polygon.boundary
    if boundary_line.is_empty:
        return 0.0
        
    mask = rasterize(
        [(boundary_line, 1)],
        out_shape=edge_band.shape,
        transform=local_transform,
        fill=0,
        all_touched=True
    )
    
    if not np.any(mask):
        return 0.0
        
    # Normalize pixel values to [0.0, 1.0]
    return float(np.mean(edge_band[mask == 1])) / 255.0

def compute_canopy_density(polygon, imagery_raster_path: str) -> float:
    """
    Computes the canopy cover percentage inside the polygon boundary.
    """
    patch, local_transform, proj_polygon, _ = patch_for_plot(polygon, imagery_raster_path, search_radius_m=0.0)
    
    if patch.shape[0] < 3:
        # Grayscale or single band (e.g., NDVI)
        band = patch[0].astype(np.float32) / 255.0
    else:
        # RGB imagery
        r = patch[0].astype(np.float32)
        g = patch[1].astype(np.float32)
        b = patch[2].astype(np.float32)
        
        # Excess Green Index (ExG) to find vegetation
        exg = 2 * g - r - b
        # Dark pixels representing shadows under tree canopy
        mean_rgb = (r + g + b) / 3.0
        
        # Platinum Tier: Dynamic relative thresholds — no hard-coded absolute values.
        # Use the local patch's own statistics to determine what counts as "green" or "dark".
        exg_threshold = float(np.percentile(exg, 75))  # Top 25% greenest pixels
        dark_threshold = float(np.percentile(mean_rgb, 25))  # Bottom 25% darkest pixels
        
        # Binary mask representing canopy (vegetation or dark shadow)
        canopy_mask = (exg > exg_threshold) | (mean_rgb < dark_threshold)
        band = canopy_mask.astype(np.float32)
        
    mask = rasterize(
        [(proj_polygon, 1)],
        out_shape=band.shape,
        transform=local_transform,
        fill=0,
        all_touched=True
    )
    
    if not np.any(mask):
        return 0.0
        
    return float(np.mean(band[mask == 1]))

class ConfidenceCalibrator:
    def __init__(self, min_confidence_threshold: float = 0.2):
        self.min_confidence_threshold = min_confidence_threshold

    def calculate_confidence(self, 
                             original_polygon, 
                             shifted_polygon, 
                             boundaries_raster_path: str, 
                             imagery_raster_path: str) -> tuple[float, float, float, float]:
        """
        Calculates the confidence score of the alignment shift.
        
        Formula: Confidence = max(0.0, (Post_Overlap - Pre_Overlap)) * (1 - Canopy_Density)
        """
        pre_overlap = compute_boundary_overlap(original_polygon, boundaries_raster_path)
        post_overlap = compute_boundary_overlap(shifted_polygon, boundaries_raster_path)
        canopy_density = compute_canopy_density(shifted_polygon, imagery_raster_path)
        
        overlap_improvement = max(0.0, post_overlap - pre_overlap)
        confidence = overlap_improvement * (1.0 - canopy_density)
        
        # Ensure confidence is clamped between 0.0 and 1.0
        confidence = max(0.0, min(1.0, confidence))
        
        return confidence, pre_overlap, post_overlap, canopy_density

    def evaluate_fix(self, 
                     original_polygon, 
                     shifted_polygon, 
                     boundaries_raster_path: str, 
                     imagery_raster_path: str,
                     dynamic_threshold: float = None) -> tuple[bool, float, str]:
        """
        Evaluate if the fix is acceptable or if it should be reverted based on confidence score.
        """
        confidence, pre, post, canopy = self.calculate_confidence(
            original_polygon, shifted_polygon, boundaries_raster_path, imagery_raster_path
        )
        
        thresh = dynamic_threshold if dynamic_threshold is not None else self.min_confidence_threshold
        
        if confidence < thresh:
            note = f"Reverted: Confidence {confidence:.3f} below threshold {thresh:.3f} (Pre: {pre:.3f}, Post: {post:.3f}, Canopy: {canopy:.3f})"
            return False, confidence, note
            
        note = f"Aligned successfully (Pre: {pre:.3f}, Post: {post:.3f}, Canopy: {canopy:.3f})"
        return True, confidence, note
