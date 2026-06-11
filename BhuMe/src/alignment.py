import cv2
import numpy as np
from shapely.affinity import translate
from rasterio.features import rasterize
from src.utils import patch_for_plot, reproject_geometry

class AlignmentEngine:
    def __init__(self, search_radius_m: float = 15.0):
        self.search_radius_m = search_radius_m

    def align_plot(self, polygon, boundaries_raster_path: str) -> tuple[object, float, float, float, float]:
        """
        Align the plot polygon to the boundaries raster.
        
        Args:
            polygon: shapely.Polygon in EPSG:4326.
            boundaries_raster_path: Path to the GeoTIFF boundary raster.
            
        Returns:
            shifted_polygon: shapely.Polygon (EPSG:4326) containing the shifted geometry.
            dX_m: Shift along X axis in meters.
            dY_m: Shift along Y axis in meters.
            match_score: Correlation value of the best template match.
            baseline_score: Correlation value at zero shift.
        """
        # Load local patch of the boundary raster (band 1) and polygon in raster CRS
        patch, local_transform, proj_polygon, raster_epsg = patch_for_plot(polygon, boundaries_raster_path, self.search_radius_m)
        edge_band = patch[0] if patch.ndim == 3 else patch
        edge_band = edge_band.astype(np.float32)
        
        # Rasterize the polygon boundary into a mask of the same size as edge_band
        boundary_line = proj_polygon.boundary
        if boundary_line.is_empty:
            return polygon, 0.0, 0.0, 0.0, 0.0
            
        full_mask = rasterize(
            [(boundary_line, 1)],
            out_shape=edge_band.shape,
            transform=local_transform,
            fill=0,
            all_touched=True
        ).astype(np.float32)
        
        if not np.any(full_mask):
            return polygon, 0.0, 0.0, 0.0, 0.0
            
        # Crop full_mask to the bounding box of the boundary pixels to form the template
        rows = np.any(full_mask, axis=1)
        cols = np.any(full_mask, axis=0)
        ymin, ymax = np.where(rows)[0][[0, -1]]
        xmin, xmax = np.where(cols)[0][[0, -1]]
        
        template = full_mask[ymin:ymax+1, xmin:xmax+1]
        
        # Perform template matching
        # edge_band is the "image", template is the "template"
        res = cv2.matchTemplate(edge_band, template, cv2.TM_CCOEFF_NORMED)
        
        # Calculate the shift (dX, dY) in meters for each pixel in the result matrix
        # and mask out any shifts that exceed search_radius_m
        res_h, res_w = res.shape
        masked_res = res.copy()
        
        for r in range(res_h):
            for c in range(res_w):
                dx_pix = c - xmin
                dy_pix = r - ymin
                # Convert pixel shift to spatial shift
                dx_m = local_transform.a * dx_pix + local_transform.b * dy_pix
                dy_m = local_transform.d * dx_pix + local_transform.e * dy_pix
                dist = np.sqrt(dx_m**2 + dy_m**2)
                if dist > self.search_radius_m:
                    masked_res[r, c] = -1.0  # Min possible value for correlation coefficient
                    
        # Find the peak correlation location in the masked result
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(masked_res)
        best_col, best_row = max_loc
        
        # Compute the final pixel shift
        dX_pix = best_col - xmin
        dY_pix = best_row - ymin
        
        # Convert pixel shift to spatial shift in raster CRS meters
        dX_m = local_transform.a * dX_pix + local_transform.b * dY_pix
        dY_m = local_transform.d * dX_pix + local_transform.e * dY_pix
        
        # Calculate baseline match score (score at 0, 0 shift)
        # If (xmin, ymin) is inside the bounds of the res matrix
        if 0 <= xmin < res_w and 0 <= ymin < res_h:
            baseline_score = float(res[ymin, xmin])
        else:
            baseline_score = -1.0
            
        # Shift the projected polygon
        shifted_proj_polygon = translate(proj_polygon, xoff=dX_m, yoff=dY_m)
        
        shifted_polygon = reproject_geometry(shifted_proj_polygon, raster_epsg, 4326)
        
        return shifted_polygon, dX_m, dY_m, float(max_val), baseline_score
