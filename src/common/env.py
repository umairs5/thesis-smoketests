"""Record library versions and platform info for every run."""

from __future__ import annotations

import importlib
import platform
import subprocess
import sys
from importlib import metadata

# Logged in every run. Missing packages raise: the environment is not what we expect.
LOGGED_PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "scipy",
    "pillow",
    "transformers",
    "accelerate",
    "qwen-vl-utils",
    "rawpy",
    "datasets",
    "huggingface-hub",
)
# Logged by module __version__ (the distribution name varies on Colab, e.g. opencv-*).
LOGGED_MODULES = ("cv2",)


def package_versions(packages: tuple[str, ...] | list[str]) -> dict[str, str]:
    """Installed version of each package. Raises PackageNotFoundError if one is missing."""
    return {name: metadata.version(name) for name in packages}


def module_versions(modules: tuple[str, ...] | list[str]) -> dict[str, str]:
    """`__version__` of each module. Raises ImportError if one is missing."""
    return {name: str(importlib.import_module(name).__version__) for name in modules}


def collect_env(
    packages: tuple[str, ...] | list[str] = LOGGED_PACKAGES,
    modules: tuple[str, ...] | list[str] = LOGGED_MODULES,
) -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {**package_versions(packages), **module_versions(modules)},
    }


def git_commit(repo_dir: str) -> str:
    """HEAD commit of the cloned repo, so every result maps to exact code."""
    out = subprocess.run(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()
