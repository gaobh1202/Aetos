from setuptools import find_packages, setup

setup(
    name="aetos_multiam",
    version="0.1.0",
    description="A benchmark for multi aerial-manipulator (AM) collaboration, built on Isaac Sim.",
    packages=find_packages("."),
    install_requires=[
        "torch",
        # Isaac Sim 6 (Python 3.12, torch 2.11): torchrl 0.15.0 + tensordict 0.15.6.
        # Isaac Sim 4.1 (Python 3.10): torchrl 0.3.1, which has no wheel for the former.
        # aetos_multiam/compat.py covers the API difference between the two.
        "torchrl>=0.15; python_version >= '3.11'",
        "torchrl==0.3.1; python_version < '3.11'",
        "tensordict",
        "hydra-core",
        "omegaconf",
        # `omni_drones` is a sibling repo (/home/benhua/OmniDrones), not on
        # PyPI -- install it with `pip install -e /home/benhua/OmniDrones`
        # (or add it to PYTHONPATH) before using this package. See
        # docs/ARCHITECTURE.md's "Dependency on OmniDrones" section.
    ],
)
