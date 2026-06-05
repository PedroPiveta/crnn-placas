import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from config import *
from build_dataset import prepare_manifests
from utils import RodoSolALPRDataset, SimpleCRNN, decode_predictions, decode_targets

def save_debug_visuals(images, log_probs, true_targets, target_lengths, epoch):
    """ Saves N images with their True vs Predicted labels to disk """
    os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)
    
    # log_probs is (Timesteps, Batch, Classes). Permute to (Batch, Timesteps, Classes)
    log_probs_batch = log_probs.permute(1, 0, 2) 
    
    for i in range(min(DEBUG_SAMPLES_PER_EPOCH, images.size(0))):
        img_np = images[i][0].cpu().numpy()
        pred_str = decode_predictions(log_probs_batch[i])
        
        true_len = target_lengths[i].item()
        true_str = decode_targets(true_targets[i].cpu(), true_len)
        
        plt.figure(figsize=(6, 2))
        plt.imshow(img_np, cmap='gray')
        plt.title(f"Epoch {epoch} | True: {true_str} | Pred: {pred_str}", 
                  color='green' if true_str == pred_str else 'red')
        plt.axis('off')
        
        save_path = os.path.join(DEBUG_OUTPUT_DIR, f"epoch_{epoch}_sample_{i}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Training on {device}")

    prepare_manifests()
    
    train_dataset = RodoSolALPRDataset(BASE_DIR, TRAIN_LABELS_FILE)
    val_dataset = RodoSolALPRDataset(BASE_DIR, VAL_LABELS_FILE)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = SimpleCRNN(NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # no final do loop de época, depois do print:
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    
    for epoch in range(1, EPOCHS + 1):
        # --- TRAINING ---
        model.train()
        train_loss = 0
        for images, targets, target_lengths in train_loader:
            images, targets = images.to(device), targets.to(device)
            
            log_probs = model(images)
            input_lengths = torch.full(size=(images.size(0),), fill_value=CTC_INPUT_LENGTH, dtype=torch.long)
            
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # --- VALIDATION ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_idx, (images, targets, target_lengths) in enumerate(val_loader):
                images, targets = images.to(device), targets.to(device)
                log_probs = model(images)
                
                input_lengths = torch.full(size=(images.size(0),), fill_value=CTC_INPUT_LENGTH, dtype=torch.long)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                val_loss += loss.item()
                
                # Save debug images on the very first batch of validation
                if SAVE_DEBUG_IMAGES and batch_idx == 0:
                    save_debug_visuals(images, log_probs, targets, target_lengths, epoch)
                    
        print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        scheduler.step(val_loss / len(val_loader))

    torch.save(model.state_dict(), "crnn_weights.pth")
    print("Training complete! Model weights saved to crnn_weights.pth")
    if SAVE_DEBUG_IMAGES:
        print(f"Check the '{DEBUG_OUTPUT_DIR}' folder to see how the model learned over time!")

if __name__ == "__main__":
    main()