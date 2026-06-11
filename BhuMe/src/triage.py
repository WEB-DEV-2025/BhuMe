import numpy as np
from rasterio.features import rasterize
from src.utils import reproject_geometry, get_utm_epsg, patch_for_plot

class PlotTriage:
    def __init__(self, area_ratio_bounds=(0.85, 1.15)):
        self.area_ratio_bounds = area_ratio_bounds

    def get_legal_area(self, properties: dict) -> float:
        """
        Extract the total legal area in square meters from the feature properties.
        Handles multiple naming conventions and unit conversions (hectares → m²).
        """
        # Priority-ordered lookup keys for the main holdings area
        # Keys ending in _sqm are already in m²; keys ending in _ha are in hectares
        holdings_sqm_keys = ["recorded_area_sqm", "holdings_area", "holding_area", "recorded_area", "legal_area", "area"]
        holdings_ha_keys = ["recorded_area_ha", "holdings_area_ha", "area_ha"]
        
        kharaba_sqm_keys = ["pot_kharaba_sqm", "pot_kharaba_area", "kharaba_area"]
        kharaba_ha_keys = ["pot_kharaba_ha", "pot_kharaba", "kharaba_ha", "pot_kharab"]
        
        def _find_value(props, keys):
            """Case-insensitive lookup with space/dash normalization."""
            for key in keys:
                match = next(
                    (v for k, v in props.items()
                     if k.lower().replace(" ", "_").replace("-", "_") == key),
                    None,
                )
                if match is not None:
                    try:
                        return float(match)
                    except (ValueError, TypeError):
                        pass
            return None
        
        # Resolve holdings area — prefer m² keys, fall back to ha keys (× 10000)
        holdings_val = _find_value(properties, holdings_sqm_keys)
        if holdings_val is None:
            ha_val = _find_value(properties, holdings_ha_keys)
            holdings_val = ha_val * 10000.0 if ha_val is not None else 0.0
        
        # Resolve kharaba area — prefer m² keys, fall back to ha keys (× 10000)
        kharaba_val = _find_value(properties, kharaba_sqm_keys)
        if kharaba_val is None:
            ha_val = _find_value(properties, kharaba_ha_keys)
            kharaba_val = ha_val * 10000.0 if ha_val is not None else 0.0
                    
        return holdings_val + kharaba_val

    def verify_area_ratio(self, polygon, properties: dict) -> tuple[bool, float, str]:
        """
        Verify that the drawn area of the polygon is close to the legal records.
        """
        # Reproject from EPSG:4326 to UTM Zone 43N or local UTM zone dynamically
        centroid = polygon.centroid
        utm_epsg = get_utm_epsg(centroid.x, centroid.y)
        
        utm_poly = reproject_geometry(polygon, 4326, utm_epsg)
        drawn_area = utm_poly.area  # In square meters
        
        legal_area = self.get_legal_area(properties)
        if legal_area <= 0:
            return True, 1.0, "Skipped: Legal area not found or is zero"
            
        ratio = drawn_area / legal_area
        low, high = self.area_ratio_bounds
        if ratio < low or ratio > high:
            return False, ratio, f"Area mismatch (drawn: {drawn_area:.1f} m2, legal: {legal_area:.1f} m2, ratio: {ratio:.3f})"
            
        return True, ratio, "Area matches legal records"

    def check_baseline_alignment(self, polygon, boundaries_raster_path: str, search_radius_m: float = 15.0) -> tuple[bool, float, str]:
        """
        Check if the current boundary of the plot already sits on strong edge pixels.
        """
        # Load local patch and polygon reprojected to raster CRS
        patch, local_transform, proj_polygon, _ = patch_for_plot(polygon, boundaries_raster_path, search_radius_m)
        
        # We only care about the single band of the boundary raster (assume band 1)
        edge_band = patch[0] if patch.ndim == 3 else patch
        
        # Rasterize the exterior boundary line of the projected polygon
        boundary_line = proj_polygon.boundary
        
        # If boundary is invalid or empty, we cannot check baseline alignment
        if boundary_line.is_empty:
            return False, 0.0, "Empty boundary"
            
        mask = rasterize(
            [(boundary_line, 1)],
            out_shape=edge_band.shape,
            transform=local_transform,
            fill=0,
            all_touched=True
        )
        
        if not np.any(mask):
            return False, 0.0, "Boundary line does not intersect patch"
            
        # Calculate mean edge strength along the boundary line
        boundary_pixels = edge_band[mask == 1]
        baseline_score = np.mean(boundary_pixels)
        
        # Platinum Tier: Dynamic relative thresholds only — no hard-coded absolute values.
        # Use the local patch's 75th percentile as the minimum bar for "strong edge".
        # This adapts automatically to each village's raster contrast.
        p75 = float(np.percentile(edge_band, 75))
        local_mean = float(np.mean(edge_band))
        local_std = float(np.std(edge_band))
        dynamic_threshold = max(p75, local_mean + 0.5 * local_std)
        
        is_aligned = bool(baseline_score > dynamic_threshold)
        
        method_note = f"Baseline edge score: {baseline_score:.1f} (thresh: {dynamic_threshold:.1f}, p75: {p75:.1f})"
        return is_aligned, baseline_score, method_note
