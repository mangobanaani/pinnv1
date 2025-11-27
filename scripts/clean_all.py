#!/usr/bin/env python
"""Clean all artifacts, checkpoints, and temporary files."""

import shutil
from pathlib import Path


def clean_all():
    """Remove all generated files and directories."""

    root = Path(__file__).resolve().parents[1]

    # Directories to clean
    dirs_to_clean = [
        root / "artifacts",
        root / "figures",
        root / "__pycache__",
        root / "pinn_warning" / "__pycache__",
    ]

    # File patterns to remove
    file_patterns = [
        "*.pyc",
        "*.pyo",
        "*.pt",
        "*.pth",
        "*.json",
        "*.png",
        "*.pdf",
        "*.npy",
        "*.npz",
    ]

    print("=" * 70)
    print("CLEANING ALL GENERATED FILES")
    print("=" * 70)

    # Clean directories
    for dir_path in dirs_to_clean:
        if dir_path.exists():
            if dir_path.name in ["artifacts", "figures"]:
                # For artifacts and figures, remove contents but keep directory
                print(f"Cleaning {dir_path.relative_to(root)}/")
                for item in dir_path.iterdir():
                    if item.is_file():
                        item.unlink()
                        print(f"  Removed: {item.name}")
                    elif item.is_dir():
                        shutil.rmtree(item)
                        print(f"  Removed directory: {item.name}/")
            else:
                # For __pycache__, remove entirely
                shutil.rmtree(dir_path)
                print(f"Removed: {dir_path.relative_to(root)}")

    # Find and remove any remaining cache files
    for pattern in ["**/__pycache__", "**/*.pyc", "**/*.pyo"]:
        for file in root.glob(pattern):
            if file.is_file():
                file.unlink()
            elif file.is_dir():
                shutil.rmtree(file)

    # Create clean directories if they don't exist
    for dir_name in ["artifacts", "figures", "data/waveforms"]:
        dir_path = root / dir_name
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created clean directory: {dir_name}/")

    print("\n" + "=" * 70)
    print("CLEANUP COMPLETE - Ready for fresh training")
    print("=" * 70)


if __name__ == "__main__":
    response = input("This will delete all training artifacts and figures. Continue? (y/n): ")
    if response.lower() == "y":
        clean_all()
    else:
        print("Cleanup cancelled.")
