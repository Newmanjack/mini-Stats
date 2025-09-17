from setuptools import setup, find_packages

setup(
    name="mini-stats",
    version="0.1.0",
    py_modules=["mini_stats"],
    install_requires=[
        "numpy",
        "pandas",
        "scipy",  # optional but recommended
    ],
    author="Your Name",
    description="Mini statistical utilities for correlation analysis",
)