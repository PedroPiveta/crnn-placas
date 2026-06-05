import os
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from config import *
from build_dataset import prepare_manifests
from utils import RodoSolALPRDataset, SimpleCRNN, decode_predictions, decode_targets

# --- METRIC: Levenshtein Edit Distance ---
def edit_distance(pred_str, true_str):
    """ Calculates the minimum number of edits to turn pred into true """
    m, n = len(pred_str), len(true_str)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_str[i-1] == true_str[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j],    # Deletion
                                   dp[i][j-1],    # Insertion
                                   dp[i-1][j-1])  # Substitution
    return dp[m][n]

def save_test_visuals(images, pred_strs, true_strs, start_idx, output_dir="test_outputs"):
    """ Saves the prediction visuals to a folder """
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(images.size(0)):
        img_np = images[i][0].cpu().numpy()
        pred_str = pred_strs[i] if pred_strs[i] != "" else "[ALL BLANKS]"
        true_str = true_strs[i]
        
        plt.figure(figsize=(6, 2))
        plt.imshow(img_np, cmap='gray')
        
        color = 'green' if true_str == pred_strs[i] else 'red'
        plt.title(f"True: {true_str} | Pred: {pred_str}", color=color, weight='bold', fontsize=14)
        plt.axis('off')
        
        save_path = os.path.join(output_dir, f"test_sample_{start_idx + i}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

def test_model():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # 1. Load the Model
    model = SimpleCRNN(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load("crnn_weights.pth", map_location=device))
    model.eval()
    
    # 2. Load the Test Data
    prepare_manifests()

    test_dataset = RodoSolALPRDataset(BASE_DIR, TEST_LABELS_FILE)
    # We can use a larger batch size for faster testing metrics calculation
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False) 
    
    print(f"Testing on {len(test_dataset)} images...")
    
    # --- Metrics Trackers ---
    total_sequences = 0
    exact_matches = 0
    total_characters = 0
    total_character_errors = 0
    
    saved_images_count = 0
    MAX_IMAGES_TO_SAVE = 10
    
    with torch.no_grad():
        for batch_idx, (images, targets, target_lengths) in enumerate(test_loader):
            images = images.to(device)
            log_probs = model(images) # Shape: (35, Batch, 11)
            
            # log_probs expects (Batch, Timesteps, Classes) for easier decoding loop
            log_probs_batch = log_probs.permute(1, 0, 2) 
            
            batch_preds = []
            batch_trues = []
            
            for i in range(images.size(0)):
                # Decode prediction
                pred_str = decode_predictions(log_probs_batch[i])
                
                true_len = target_lengths[i].item()
                true_str = decode_targets(targets[i].cpu(), true_len)
                
                batch_preds.append(pred_str)
                batch_trues.append(true_str)
                
                # --- Update Metrics ---
                total_sequences += 1
                if pred_str == true_str:
                    exact_matches += 1
                    
                total_characters += len(true_str)
                total_character_errors += edit_distance(pred_str, true_str)
            
            # --- Save visuals for the first few batches ---
            if saved_images_count < MAX_IMAGES_TO_SAVE:
                save_test_visuals(images, batch_preds, batch_trues, saved_images_count)
                saved_images_count += images.size(0)
    
    # --- Final Metric Calculation ---
    sequence_accuracy = (exact_matches / total_sequences) * 100
    character_error_rate = (total_character_errors / total_characters) * 100
    
    print("-" * 30)
    print("FINAL TEST METRICS")
    print("-" * 30)
    print(f"Total Sequences Tested: {total_sequences}")
    print(f"Sequence Accuracy (Exact Match): {sequence_accuracy:.2f}%")
    print(f"Character Error Rate (CER):      {character_error_rate:.2f}%")
    print("-" * 30)
    print(f"Saved {MAX_IMAGES_TO_SAVE} prediction examples to the 'test_outputs' folder.")

if __name__ == "__main__":
    test_model()