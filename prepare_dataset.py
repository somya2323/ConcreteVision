import os
import xml.etree.ElementTree as ET
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ==========================================================
# DATASET PATHS
# ==========================================================

DATASET_PATH = "datasets/MBDD2025"

IMAGE_DIR = os.path.join(DATASET_PATH, "JPEGImages")
ANNOTATION_DIR = os.path.join(DATASET_PATH, "Annotations")

CSV_NAME = "dataset.csv"

# ==========================================================
# CHECK DATASET
# ==========================================================

if not os.path.exists(IMAGE_DIR):
    raise FileNotFoundError(f"Image folder not found:\n{IMAGE_DIR}")

if not os.path.exists(ANNOTATION_DIR):
    raise FileNotFoundError(f"Annotation folder not found:\n{ANNOTATION_DIR}")

# ==========================================================
# INITIALIZATION
# ==========================================================

records = []

class_counts = {
    "crack": 0,
    "leakage": 0,
    "corrosion": 0,
    "abscission": 0,
    "bulge": 0
}

missing_images = 0
corrupt_images = 0

xml_files = sorted(
    [f for f in os.listdir(ANNOTATION_DIR) if f.endswith(".xml")]
)

print("=" * 60)
print("READING MBDD2025 DATASET")
print("=" * 60)

# ==========================================================
# READ XML FILES
# ==========================================================

for xml_file in tqdm(xml_files):

    xml_path = os.path.join(ANNOTATION_DIR, xml_file)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # ------------------------------------------------------
    # Image name
    # XML filename is incorrect (1.jpg)
    # Use XML filename instead
    # Hefei1.xml -> Hefei1.jpg
    # ------------------------------------------------------

    image_name = os.path.splitext(xml_file)[0] + ".jpg"

    image_path = os.path.join(IMAGE_DIR, image_name)

    # ------------------------------------------------------
    # Image exists?
    # ------------------------------------------------------

    if not os.path.exists(image_path):
        missing_images += 1
        continue

    # ------------------------------------------------------
    # Image readable?
    # ------------------------------------------------------

    try:
        Image.open(image_path).verify()
    except Exception:
        corrupt_images += 1
        continue

    # ------------------------------------------------------
    # Create one record
    # ------------------------------------------------------

    record = {
        "image": image_path,
        "crack": 0,
        "leakage": 0,
        "corrosion": 0,
        "abscission": 0,
        "bulge": 0
    }

    # ------------------------------------------------------
    # Read all defects in image
    # ------------------------------------------------------

    for obj in root.findall("object"):

        label = obj.find("name").text.strip().lower()

        if label in record:
            record[label] = 1
            class_counts[label] += 1

    records.append(record)

# ==========================================================
# CREATE DATAFRAME
# ==========================================================

df = pd.DataFrame(records)

df.to_csv(CSV_NAME, index=False)

# ==========================================================
# PRINT STATISTICS
# ==========================================================

print("\n")
print("=" * 60)
print("DATASET STATISTICS")
print("=" * 60)

print(f"Total XML Files : {len(xml_files)}")
print(f"Images Loaded   : {len(df)}")
print(f"Missing Images  : {missing_images}")
print(f"Corrupt Images  : {corrupt_images}")

print("\nDefect Counts")
print("-" * 30)

for cls, count in class_counts.items():
    print(f"{cls:<15}: {count}")

print("\nCSV Saved Successfully")
print(f"File : {CSV_NAME}")

print("\nFirst 5 Rows")
print("-" * 60)
print(df.head())

print("\nDataset Ready!")