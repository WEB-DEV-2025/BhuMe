import pyproj
import rasterio
from rasterio.windows import from_bounds
from shapely.ops import transform
import numpy as np

def get_utm_epsg(longitude: float, latitude: float) -> int:
    """
    Dynamically calculate the UTM EPSG code for a given longitude and latitude.
    """
    zone = int((longitude + 180) / 6) + 1
    # EPSG: 32600 + zone for Northern Hemisphere
    # EPSG: 32700 + zone for Southern Hemisphere
    base = 32600 if latitude >= 0 else 32700
    return base + zone

def reproject_geometry(geometry, from_crs_code: int, to_crs_code: int):
    """
    Reproject a Shapely geometry from one EPSG code to another.
    """
    from_crs = pyproj.CRS(f'EPSG:{from_crs_code}')
    to_crs = pyproj.CRS(f'EPSG:{to_crs_code}')
    transformer = pyproj.Transformer.from_crs(from_crs, to_crs, always_xy=True).transform
    return transform(transformer, geometry)

def patch_for_plot(polygon, raster_path: str, search_radius_m: float = 15.0):
    """
    Extracts a local pixel patch from a raster centered on a polygon (WGS84).
    
    Args:
        polygon: shapely.geometry.Polygon in EPSG:4326.
        raster_path: Path to the GeoTIFF raster.
        search_radius_m: Padding in meters around the polygon bounding box.
        
    Returns:
        patch: Numpy array of shape (C, H, W).
        local_transform: Affine transform mapping pixel coordinates of the patch to the raster's CRS.
        proj_polygon: Polygon reprojected into the raster's CRS.
        raster_crs_epsg: Integer EPSG code of the raster's CRS.
    """
    with rasterio.open(raster_path) as src:
        # Reproject polygon from EPSG:4326 to raster's native CRS
        raster_crs = src.crs
        wgs84 = pyproj.CRS('EPSG:4326')
        transformer = pyproj.Transformer.from_crs(wgs84, raster_crs, always_xy=True).transform
        proj_polygon = transform(transformer, polygon)
        
        # Determine bounding box in raster CRS
        minx, miny, maxx, maxy = proj_polygon.bounds
        
        # Add padding in meters
        minx -= search_radius_m
        miny -= search_radius_m
        maxx += search_radius_m
        maxy += search_radius_m
        
        # Determine window
        window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        
        # Read the window; use boundless=True to pad with 0 if window goes outside raster limits
        patch = src.read(window=window, boundless=True, fill_value=0)
        
        # Retrieve the affine transform for this windowed crop
        local_transform = rasterio.windows.transform(window, src.transform)
        
        return patch, local_transform, proj_polygon, src.crs.to_epsg()
