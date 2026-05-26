from setuptools import setup, find_packages

setup(
    name="strep_lib",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
        "torch",
        "torchvision",
        "matplotlib",
        "seaborn",
        "pyyaml",
    ],
)
