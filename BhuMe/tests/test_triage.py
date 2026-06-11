from shapely.geometry import Polygon
from src.triage import PlotTriage

def test_get_legal_area():
    triage = PlotTriage()
    
    # Test perfect match
    props1 = {"holdings_area": 120.5, "pot_kharaba_area": 10.0}
    assert triage.get_legal_area(props1) == 130.5
    
    # Test alternative casing
    props2 = {"Holding Area": "100.0", "Pot-Kharaba": "15.5"}
    assert triage.get_legal_area(props2) == 115.5
    
    # Test empty or missing
    props3 = {"other_col": 50.0}
    assert triage.get_legal_area(props3) == 0.0

def test_verify_area_ratio():
    triage = PlotTriage(area_ratio_bounds=(0.85, 1.15))
    
    # Create a small polygon (approx 10m x 10m in UTM meters around India: lon 73.0, lat 19.0)
    # 1 degree lat is ~ 111km -> 0.0001 deg is ~11m
    # 1 degree lon is ~ 105km -> 0.0001 deg is ~10.5m
    poly = Polygon([
        (73.0000, 19.0000),
        (73.0001, 19.0000),
        (73.0001, 19.0001),
        (73.0000, 19.0001),
        (73.0000, 19.0000)
    ])
    
    # Let's calculate the actual area first to align our mock legal area
    from src.utils import reproject_geometry, get_utm_epsg
    utm_epsg = get_utm_epsg(73.00005, 19.00005)
    utm_poly = reproject_geometry(poly, 4326, utm_epsg)
    actual_area = utm_poly.area
    
    # Case 1: Area matches
    props_match = {"holdings_area": actual_area}
    ok, ratio, msg = triage.verify_area_ratio(poly, props_match)
    assert ok is True
    assert 0.85 <= ratio <= 1.15
    
    # Case 2: Area mismatch (drawn area is too large relative to legal)
    props_small = {"holdings_area": actual_area * 0.5}
    ok, ratio, msg = triage.verify_area_ratio(poly, props_small)
    assert ok is False
    assert ratio > 1.15
    
    # Case 3: Area mismatch (drawn area is too small relative to legal)
    props_large = {"holdings_area": actual_area * 2.0}
    ok, ratio, msg = triage.verify_area_ratio(poly, props_large)
    assert ok is False
    assert ratio < 0.85
