from pathlib import Path
import requests
import zipfile
import os

KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/vadimkurochkin/wikitext-103"
)
OUTPUT_DIR = Path("./data")
ARCHIVE_NAME = "wikitext-103.zip"


def download_file(url: str, destination: Path) -> None:
    print("Downloading dataset...")

    with requests.get(url, stream=True) as response:
        response.raise_for_status()

        with destination.open("wb") as file:
            for part in response.iter_content(chunk_size=8192):
                if part:
                    file.write(part)

    print(f"Downloaded zip file to: {destination}")


def extract_archive(archive_path: Path, target_dir: Path) -> None:
    print("Extracting files...")

    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(target_dir)

    print(f"Extracted dataset to: {target_dir}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = OUTPUT_DIR / ARCHIVE_NAME

    download_file(KAGGLE_DATASET_URL, archive_path)
    extract_archive(archive_path, OUTPUT_DIR)

    os.remove(archive_path)


if __name__ == "__main__":
    main()
