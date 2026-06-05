import csv
import os
import re

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import *


def _parse_plate_text(annotation_path):
    plate_text = None

    with open(annotation_path, "r", encoding="utf-8") as annotation_file:
        for line in annotation_file:
            if line.startswith("plate:"):
                plate_text = line.split("plate:", 1)[1].strip().upper()
                break

    if not plate_text:
        raise ValueError(f"Plate text not found in {annotation_path}")

    plate_text = re.sub(r"[^A-Z0-9]", "", plate_text)
    return plate_text


def _parse_plate_corners(annotation_path):
    """
    Retorna os 4 cantos da placa como array (4, 2) na ordem:
    topo-esquerdo, topo-direito, baixo-direito, baixo-esquerdo.
    """
    with open(annotation_path, "r", encoding="utf-8") as annotation_file:
        for line in annotation_file:
            if line.startswith("corners:"):
                numbers = [int(v) for v in re.findall(r"\d+", line)]
                if len(numbers) == 8:
                    corners = np.array(numbers, dtype=np.float32).reshape(4, 2)
                    return corners
    return None


def _warp_plate(image_np, corners):
    """
    Bug #2 corrigido: aplica transformacao de perspectiva usando os 4 cantos reais
    da placa, ao inves de um simples crop retangular (min/max x,y).
    O crop retangular incluia areas fora da placa em imagens com perspectiva,
    adicionando ruido desnecessario para o modelo.
    """
    tl, tr, br, bl = corners

    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    dst_w = int(max(width_top, width_bot))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    dst_h = int(max(height_left, height_right))

    if dst_w == 0 or dst_h == 0:
        return None

    dst_corners = np.array([
        [0,         0        ],
        [dst_w - 1, 0        ],
        [dst_w - 1, dst_h - 1],
        [0,         dst_h - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst_corners)
    warped = cv2.warpPerspective(image_np, M, (dst_w, dst_h))
    return warped


def encode_plate_text(plate_text):
    encoded = []
    for char in plate_text:
        if char not in CHAR_TO_IDX:
            raise ValueError(f"Unsupported character '{char}' in plate '{plate_text}'")
        encoded.append(CHAR_TO_IDX[char])
    return encoded


def decode_targets(targets, target_length):
    return "".join(IDX_TO_CHAR[int(token)] for token in targets[:target_length] if int(token) != 0)


class RodoSolALPRDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_root, csv_file):
        self.dataset_root = dataset_root
        self.data = []

        with open(csv_file, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                self.data.append((row["filename"], row["label"]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename, label_text = self.data[idx]

        image_path = os.path.normpath(os.path.join(self.dataset_root, filename))
        annotation_path = os.path.splitext(image_path)[0] + ".txt"

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Missing image file: {image_path}")
        if not os.path.exists(annotation_path):
            raise FileNotFoundError(f"Missing annotation file: {annotation_path}")

        # Bug #2 corrigido: usa warpPerspective em vez de crop retangular simples.
        # O crop antigo (min/max x,y) incluia areas fora da placa quando ela estava
        # inclinada. Agora corrigimos a perspectiva para um retangulo frontal perfeito.
        image_np = cv2.imread(image_path)
        corners = _parse_plate_corners(annotation_path)
        if corners is not None:
            warped = _warp_plate(image_np, corners)
            if warped is not None:
                image_np = warped

        # Converte para escala de cinza e redimensiona para o tamanho esperado pelo modelo
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)
        image_tensor = torch.from_numpy(gray.astype("float32") / 255.0).unsqueeze(0)

        label_text = re.sub(r"[^A-Z0-9]", "", label_text.upper())
        targets = encode_plate_text(label_text)
        target_length = len(targets)

        if target_length > MAX_LABEL_LENGTH:
            raise ValueError(f"Label '{label_text}' exceeds MAX_LABEL_LENGTH={MAX_LABEL_LENGTH}")

        while len(targets) < MAX_LABEL_LENGTH:
            targets.append(0)

        targets_tensor = torch.tensor(targets, dtype=torch.long)
        target_length_tensor = torch.tensor(target_length, dtype=torch.long)

        return image_tensor, targets_tensor, target_length_tensor


# --- 2. THE CRNN MODEL ---
class SimpleCRNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCRNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)          # <- add
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)          # <- add
        self.pool2 = nn.MaxPool2d(2, 2)

        rnn_input_size = 64 * (IMAGE_HEIGHT // 4)
        self.rnn = nn.LSTM(input_size=rnn_input_size, hidden_size=128,
                           bidirectional=True, num_layers=2, dropout=0.3)  # <- dropout
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))   # <- bn antes do relu
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        b, c, h, w = x.size()
        x = x.view(b, c * h, w)
        x = x.permute(2, 0, 1)
        x, _ = self.rnn(x)
        x = self.fc(x)
        return F.log_softmax(x, dim=2)

def decode_predictions(log_probs):
    """
    Bug #3 corrigido: dim=-1 em vez de dim=1 para ser robusto ao shape do tensor.

    Esta funcao recebe log_probs com shape (Timesteps, Classes) — ou seja, um
    unico exemplo apos o permute em train.py/test.py. O argmax deve ser na
    dimensao das classes, que e sempre a ULTIMA (-1), independente do numero
    de dimensoes. Usar dim=1 funcionava acidentalmente para (T, C), mas
    quebraria silenciosamente se o shape mudasse.
    """
    preds = torch.argmax(log_probs, dim=-1).cpu().tolist()
    decoded = []
    prev_char = None

    for pred in preds:
        if pred != prev_char:
            if pred != 0:
                decoded.append(IDX_TO_CHAR.get(pred, ""))
        prev_char = pred

    return "".join(decoded)