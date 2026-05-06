from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent
README = ROOT / "README.md"


setup(
    name="dune-params",
    version="0.1.0",
    author="Lucas de Freitas Pereira",
    author_email="lucas.defreitas@unican.es",
    description="Dune toe, crest and heel identification from cross-shore coastal profiles.",
    long_description=README.read_text(encoding="utf-8") if README.exists() else "",
    long_description_content_type="text/markdown",
    url="https://github.com/IHCantabria/dune_params",
    project_urls={
        "Source": "https://github.com/IHCantabria/dune_params",
        "Issues": "https://github.com/IHCantabria/dune_params/issues",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23,<2.0",
        "pandas>=1.5,<2.0",
        "scipy>=1.9,<1.12",
        "geopandas>=0.12,<0.15",
        "shapely>=1.8,<2.1",
        "pyproj>=3.3,<3.7",
        "fiona>=1.8",
        "pyogrio>=0.5",
        "pyarrow>=10,<15",
        "matplotlib>=3.6,<3.9",
        "tqdm>=4.64",
        "packaging>=21",
    ],
    extras_require={
        "pybeach": [
            "scikit-learn>=0.24.2,<0.25",
            "pybeach==0.1.3",
        ],
        "examples": [
            "jupyterlab>=3",
            "ipykernel>=6",
            "contextily>=1.3",
            "xyzservices>=2023.2",
        ],
        "dev": [
            "pytest>=7",
            "build>=1.0",
            "twine>=4",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Scientific/Engineering :: Hydrology",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)