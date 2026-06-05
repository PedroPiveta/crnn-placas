# preprocess_dataset.py  — roda UMA vez antes de treinar
import cv2
import numpy as np
import csv
import os
from config import *
from utils import _parse_plate_corners, _warp_plate

def preprocess(csv_input, csv_output):
    rows = []
    with open(csv_input, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["filename"], row["label"]))

    out_rows = []
    for filename, label in rows:
        image_path      = os.path.normpath(os.path.join(BASE_DIR, filename))
        annotation_path = os.path.splitext(image_path)[0] + ".txt"

        image_np = cv2.imread(image_path)
        corners  = _parse_plate_corners(annotation_path)
        if corners is not None:
            warped = _warp_plate(image_np, corners)
            if warped is not None:
                image_np = warped

        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)

        # salva no mesmo lugar com sufixo _pre
        out_path = os.path.splitext(image_path)[0] + "_pre.png"
        cv2.imwrite(out_path, gray)
        out_rows.append((out_path, label))

    with open(csv_output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(out_rows)

    print(f"Salvo {len(out_rows)} imagens → {csv_output}")

if __name__ == "__main__":
    preprocess(TRAIN_LABELS_FILE, TRAIN_LABELS_FILE.replace(".csv", "_pre.csv"))
    preprocess(VAL_LABELS_FILE,   VAL_LABELS_FILE.replace(".csv",   "_pre.csv"))
    preprocess(TEST_LABELS_FILE,  TEST_LABELS_FILE.replace(".csv",  "_pre.csv"))