from setuptools import setup, find_packages

setup(
    name="village-alignment-pipeline",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "geopandas>=0.14.0",
        "shapely>=2.0.0",
        "pyproj>=3.6.0",
        "rasterio>=1.3.0",
        "numpy>=1.24.0",
        "opencv-python>=4.7.0",
        "scikit-learn>=1.2.0",
    ],
)
