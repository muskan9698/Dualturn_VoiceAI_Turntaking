from setuptools import setup, find_packages

setup(
    name="dualturn",
    version="1.0.0",
    description="DualTurn: Learning Turn-Taking from Dual-Channel Generative Speech Pretraining",
    author="Anonymous",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1",
        "torchaudio>=2.1",
        "transformers>=4.37",
        "peft>=0.7",
        "datasets",
        "numpy",
        "scipy",
        "scikit-learn",
        "pyyaml",
        "tqdm",
        "wandb",
        "soundfile",
        "matplotlib",
    ],
)
