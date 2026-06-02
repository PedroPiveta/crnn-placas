import os
import random
import csv
import numpy as np
import torchvision
from PIL import Image
from config import *

def create_split(split_name, split_dir, num_samples, base_mnist):
    os.makedirs(split_dir, exist_ok=True)
    csv_path = os.path.join(BASE_DIR, f"{split_name}_labels.csv")
    
    img_width = 28 * MAX_DIGITS
    
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "label"])
        
        for i in range(num_samples):
            # Create blank grayscale canvas
            img_np = np.zeros((28, img_width), dtype=np.uint8)
            seq_len = random.randint(3, MAX_DIGITS)
            label_str = ""
            
            for j in range(seq_len):
                digit_idx = random.randint(0, len(base_mnist) - 1)
                digit_img, digit_label = base_mnist[digit_idx]
                
                # Paste digit onto canvas
                img_np[:, j*28 : (j+1)*28] = np.array(digit_img)
                label_str += str(digit_label)
                
            # Save image
            filename = f"{split_name}_{i:05d}.png"
            img_pil = Image.fromarray(img_np)
            img_pil.save(os.path.join(split_dir, filename))
            
            # Save label
            writer.writerow([filename, label_str])
            
    print(f"Saved {num_samples} images to {split_dir} and labels to {csv_path}")

if __name__ == "__main__":
    print("Downloading/Loading Base MNIST...")
    # We use the standard MNIST train set to build our synthetic train/val
    base_train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
    # We use the standard MNIST test set to build our synthetic test set
    base_test = torchvision.datasets.MNIST(root='./data', train=False, download=True)
    
    print("Generating Datasets. Have your students inspect the 'captcha_data' folder!")
    create_split("train", TRAIN_DIR, 2000, base_train)
    create_split("val", VAL_DIR, 400, base_train)
    create_split("test", TEST_DIR, 400, base_test)