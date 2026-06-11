import os
import tempfile
import pytest
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon
from src.utils import patch_for_plot, reproject_geometry
from src.alignment import AlignmentEngine
from src.calibration import ConfidenceCalibrator

def create_mock_raster(filename, width=100, height=100, bands=1, edge_offset=0):
    # Top-left corner in UTM 43N: X=300000, Y=2100000
    # 1 pixel = 1 meter
    transform = from_origin(300000, 2100000, 1.0, 1.0)
    data = np.zeros((bands, height, width), dtype=np.uint8)
    
    if bands == 1:
        # Draw a square boundary representing a physical field edge
        # Offset the edge if specified to simulate alignment shift
        r_start, r_end = 30 + edge_offset, 70 + edge_offset
        c_start, c_end = 30 + edge_offset, 70 + edge_offset
        
        data[0, r_start:r_end, c_start] = 255
        data[0, r_start:r_end, c_end] = 255
        data[0, r_start, c_start:c_end] = 255
        data[0, r_end, c_start:c_end] = 255
    else:
        # Imagery: bands=3. Initialize background to non-canopy (e.g. 120)
        data[0, :, :] = 120
        data[1, :, :] = 120
        data[2, :, :] = 120
        # Draw canopy cover inside the region
        data[0, 40:60, 40:60] = 40   # Red
        data[1, 40:60, 40:60] = 160  # Green (high vegetation)
        data[2, 40:60, 40:60] = 40   # Blue
        
    with rasterio.open(
        filename,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=bands,
        dtype=rasterio.uint8,
        crs='EPSG:32643',
        transform=transform,
    ) as dst:
        dst.write(data)

@pytest.fixture
def mock_files():
    # Setup temporary directory and mock GeoTIFF files
    temp_dir = tempfile.TemporaryDirectory()
    boundary_path = os.path.join(temp_dir.name, "boundaries.tif")
    imagery_path = os.path.join(temp_dir.name, "imagery.tif")
    
    # Create boundary raster with the physical square at offset +5 (shifted right/down)
    create_mock_raster(boundary_path, bands=1, edge_offset=5)
    # Create imagery raster with canopy cover
    create_mock_raster(imagery_path, bands=3)
    
    yield boundary_path, imagery_path
    
    temp_dir.cleanup()

def test_alignment_and_calibration(mock_files):
    boundary_path, imagery_path = mock_files
    
    # Create original polygon in UTM meters, matching the original position (row 30 to 70, col 30 to 70)
    # Origin: (300000, 2100000), Pixel size is 1.0 (X increases right, Y decreases down)
    # Row 30: Y = 2100000 - 30 = 2099970
    # Row 70: Y = 2100000 - 70 = 2099930
    # Col 30: X = 300000 + 30 = 300030
    # Col 70: X = 300000 + 70 = 300070
    utm_poly = Polygon([
        (300030, 2099970),
        (300070, 2099970),
        (300070, 2099930),
        (300030, 2099930),
        (300030, 2099970)
    ])
    
    # Reproject to EPSG:4326 to feed into the pipeline
    wgs_poly = reproject_geometry(utm_poly, 32643, 4326)
    
    # Initial alignment check: template matching should shift it to match the offset of +5
    # Row 35 to 75, Col 35 to 75 (shift of dX = 5, dY = -5 in meters because Y decreases down)
    engine = AlignmentEngine(search_radius_m=15.0)
    shifted_wgs, dX_m, dY_m, match_score, baseline_score = engine.align_plot(wgs_poly, boundary_path)
    
    # Verify the pixel shift is exactly translated to meters
    # The physical offset was 5 pixels in row and col.
    # col shift = +5 -> dX_m = +5.0
    # row shift = +5 -> dY_m = -5.0 (since Y goes down in raster)
    assert abs(dX_m - 5.0) < 0.1
    assert abs(dY_m - (-5.0)) < 0.1
    assert match_score > baseline_score
    
    # Verify shape preservation (Area check)
    original_area = utm_poly.area
    # Reproject shifted polygon back to UTM to check area
    shifted_utm = reproject_geometry(shifted_wgs, 4326, 32643)
    assert abs(shifted_utm.area - original_area) < 0.01
    
    # Test confidence calibration
    calibrator = ConfidenceCalibrator()
    conf, pre, post, canopy = calibrator.calculate_confidence(
        wgs_poly, shifted_wgs, boundary_path, imagery_path
    )
    
    assert post > pre
    assert conf > 0.0
    assert 0.0 <= canopy <= 1.0
