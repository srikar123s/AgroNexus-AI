"""Check the local inputs used by the crop recommendation endpoints."""

from .catalog import CATALOG_PATH, DATA, ROOT
from .local_evidence import CLIMATE_PATH, HISTORY_PATH

RAW_HISTORY_PATH = DATA / "crop_production_history.csv"


def missing_crop_datasets(*, catalog_only=False):
    groups = [(CATALOG_PATH,)]
    if not catalog_only:
        groups.extend(((CLIMATE_PATH,), (HISTORY_PATH, RAW_HISTORY_PATH)))
    return [
        " or ".join(path.relative_to(ROOT).as_posix() for path in group)
        for group in groups
        if not any(path.is_file() for path in group)
    ]


def dataset_setup_message(missing):
    paths = "; ".join(missing)
    return (
        f"Crop dataset setup required. Missing {paths}. "
        "Place authorized local copies at the documented paths in docs/DATASET_REGISTRY.md "
        "and restart the backend."
    )


if __name__ == "__main__":
    missing = missing_crop_datasets()
    if missing:
        raise SystemExit(dataset_setup_message(missing))
    print("Crop recommendation dataset paths are available.")
