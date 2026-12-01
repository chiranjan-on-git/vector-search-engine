from pathlib import Path
import zipfile

ROOT = Path.cwd()
OUTPUT = ROOT.parent / "vector-search-engine-2-current.zip"

EXCLUDED_DIRS = {
    ".venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
}

EXCLUDED_FILES = {
    ".env",
    ".DS_Store",
}

EXCLUDED_SUFFIXES = {".pyc", ".pyo"}

if not (ROOT / "frontend").is_dir():
    raise SystemExit(
        "ERROR: frontend folder not found. "
        "Run this script from vector-search-engine-2."
    )

if not (ROOT / "vector_search").is_dir():
    raise SystemExit(
        "ERROR: vector_search folder not found. "
        "Check that you are in the project root."
    )

count = 0

with zipfile.ZipFile(
    OUTPUT, "w", compression=zipfile.ZIP_DEFLATED
) as archive:

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue

        relative = path.relative_to(ROOT)

        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue

        if path.name in EXCLUDED_FILES:
            continue

        if path.suffix in EXCLUDED_SUFFIXES:
            continue

        # Exclude secrets but preserve the example template.
        if path.name.startswith(".env") and path.name != ".env.example":
            continue

        archive.write(path, relative.as_posix())
        count += 1

print("\nPROJECT ZIP CREATED SUCCESSFULLY")
print(f"Files included: {count}")
print(f"Location: {OUTPUT}")
print(f"Size: {OUTPUT.stat().st_size / (1024 * 1024):.2f} MB")

if (ROOT / "data" / "index.json").exists():
    print("Existing data/index.json: INCLUDED")
else:
    print("Existing data/index.json: NOT FOUND")
