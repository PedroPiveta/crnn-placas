import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
from config import *

# --- 1. DATASET CLASS ---
class DiskCaptchaDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, csv_file):
        self.img_dir = img_dir
        self.data = []
        
        # Read the CSV to get filenames and labels
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.data.append((row['filename'], row['label']))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename, label_str = self.data[idx]
        
        # Load image from disk and normalize
        img_path = os.path.join(self.img_dir, filename)
        img = Image.open(img_path).convert('L') # Grayscale
        img_tensor = torch.tensor(np.array(img), dtype=torch.float32) / 255.0
        img_tensor = img_tensor.unsqueeze(0) # Add channel dim: (1, 28, 140)
        
        # Convert string "371" to tensor [4, 8, 2] (Remember: 0 is CTC Blank)
        targets = [int(char) + 1 for char in label_str]
        target_len = len(targets)
        
        # Pad target to MAX_DIGITS
        while len(targets) < MAX_DIGITS:
            targets.append(0)
            
        targets = torch.tensor(targets, dtype=torch.long)
        
        return img_tensor, targets, target_len

# --- 2. THE CRNN MODEL ---
class SimpleCRNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCRNN, self).__init__()
        # CNN
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2) 
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2) 
        
        # RNN
        self.rnn = nn.RNN(input_size=448, hidden_size=128, bidirectional=True, num_layers=2)
        #self.rnn = nn.LSTM(input_size=448, hidden_size=128, bidirectional=True, num_layers=2)
        
        # Classifier
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x) # (Batch, 64, 7, 35)
        
        b, c, h, w = x.size()
        x = x.view(b, c * h, w) # (Batch, 448, 35)
        x = x.permute(2, 0, 1)  # (35, Batch, 448)
        
        x, _ = self.rnn(x)      # (35, Batch, 256)
        x = self.fc(x)          # (35, Batch, Num_Classes)
        return F.log_softmax(x, dim=2)

# --- 3. DECODING LOGIC ---
def decode_predictions(log_probs):
    """ Converts a single sequence of log_probs into a string """
    preds = torch.argmax(log_probs, dim=1).cpu().numpy()
    decoded = []
    prev_char = -1
    for p in preds:
        if p != prev_char:
            if p != 0: # 0 is blank
                decoded.append(str(p - 1))
        prev_char = p
    return "".join(decoded)