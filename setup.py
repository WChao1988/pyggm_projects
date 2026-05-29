from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8")

INSTALL_REQUIRES = [
    "numpy>=1.22",
    "pandas>=1.5",
    "scipy>=1.8",
    "numba>=0.56",
]

setup(
    name="pyggms",
    version="0.1.0",
    description="A Python package for seafloor topography modeling using GGM and EGGM.",
    long_description=README,
    long_description_content_type="text/markdown",
    author="Luting Hua, Chao Wang, Jieru Zhan, Xiaohui Liu",
    url="https://github.com/WChao1988/pyggm_projects",
    project_urls={
        "Repository": "https://github.com/WChao1988/pyggm_projects",
        "Issues": "https://github.com/WChao1988/pyggm_projects/issues",
    },
    packages=find_packages(include=["pyggms", "pyggms.*"]),
    python_requires=">=3.9",
    install_requires=INSTALL_REQUIRES,
    keywords=[
        "bathymetry",
        "gravity-geologic method",
        "free-air gravity anomaly",
        "seafloor topography",
        "geophysics",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Scientific/Engineering :: Physics",
    ],
)
