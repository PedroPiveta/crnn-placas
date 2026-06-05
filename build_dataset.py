import os
import csv
import re

from config import *

def _read_plate_label(annotation_path):
    with open(annotation_path, "r", encoding="utf-8") as annotation_file:
        for line in annotation_file:
            if line.startswith("plate:"):
                plate_text = line.split("plate:", 1)[1].strip().upper()
                return re.sub(r"[^A-Z0-9]", "", plate_text)

    raise ValueError(f"Plate label not found in {annotation_path}")


def create_split(split_name, split_rows, output_csv):
    skipped_missing_images = 0
    skipped_missing_annotations = 0

    with open(output_csv, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "label"])

        for relative_image_path in split_rows:
            image_path = os.path.normpath(os.path.join(BASE_DIR, relative_image_path))
            annotation_path = os.path.splitext(image_path)[0] + ".txt"
            if not os.path.exists(image_path):
                skipped_missing_images += 1
                continue
            if not os.path.exists(annotation_path):
                skipped_missing_annotations += 1
                continue

            label_text = _read_plate_label(annotation_path)
            writer.writerow([relative_image_path, label_text])

    kept = len(split_rows) - skipped_missing_images - skipped_missing_annotations
    print(
        f"Saved {kept} labels to {output_csv} "
        f"(skipped {skipped_missing_images} missing images, {skipped_missing_annotations} missing annotations)"
    )


def prepare_manifests():
    split_groups = {"training": [], "validation": [], "testing": []}

    with open(SPLIT_FILE, "r", encoding="utf-8") as split_file:
        for line in split_file:
            line = line.strip()
            if not line:
                continue

            relative_image_path, split_name = line.split(";", 1)
            split_name = split_name.strip()
            if split_name not in split_groups:
                continue
            split_groups[split_name].append(relative_image_path)

    create_split("training", split_groups["training"], TRAIN_LABELS_FILE)
    create_split("validation", split_groups["validation"], VAL_LABELS_FILE)
    create_split("testing", split_groups["testing"], TEST_LABELS_FILE)

if __name__ == "__main__":
    print("Generating manifests from the RodoSol-ALPR split file...")
    prepare_manifests()