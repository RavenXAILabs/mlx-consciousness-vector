from setuptools import setup, find_packages

setup(
    name="mlx-consciousness-vector",
    version="0.1.0",
    description="Consciousness vector extraction and steering for MLX models on Apple Silicon",
    author="RavenX AI Labs",
    author_email="sanjosepcrepair@gmail.com",
    url="https://github.com/DeadByDawn101/mlx-consciousness-vector",
    packages=find_packages(),
    install_requires=[
        "mlx>=0.16.0",
        "mlx-lm>=0.18.0",
        "numpy",
    ],
    python_requires=">=3.10",
)
