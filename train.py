import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from dataset import CharacterDataset, HandwrittenWordDataset, get_char_mapping
from models import DigitCharCNN, CRNN

def train_cnn(dataset_name="mnist", epochs=3, batch_size=64, lr=0.001, subset_size=10000):
    print(f"--- Training CNN Classifier on {dataset_name.upper()} ---")
    
    # 1. Load datasets
    train_dataset = CharacterDataset(dataset_name=dataset_name, train=True, download=True)
    test_dataset = CharacterDataset(dataset_name=dataset_name, train=False, download=True)
    
    num_classes = len(train_dataset.chars)
    
    # Subset for fast training on CPU
    if subset_size and subset_size < len(train_dataset):
        print(f"Using a subset of {subset_size} images for fast CPU training.")
        indices = torch.randperm(len(train_dataset))[:subset_size]
        train_dataset = Subset(train_dataset, indices)
        
        test_subset_size = min(int(subset_size * 0.2), len(test_dataset))
        test_indices = torch.randperm(len(test_dataset))[:test_subset_size]
        test_dataset = Subset(test_dataset, test_indices)
        
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 2. Setup model, loss, optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCharCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 3. Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (imgs, labels, _) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * imgs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        # Test validation
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for imgs, labels, _ in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                test_loss += loss.item() * imgs.size(0)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
                
        val_loss = test_loss / test_total
        val_acc = test_correct / test_total
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {epoch_loss:.4f} Acc: {epoch_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")
        
    # Save model
    os.makedirs("models", exist_ok=True)
    save_path = f"models/cnn_model_{dataset_name}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Successfully saved CNN weights to {save_path}\n")
    return model


def collate_fn(batch):
    """Custom collate function for CRNN DataLoader to handle variable-length labels."""
    images, targets, target_lengths, words = zip(*batch)
    images = torch.stack(images, dim=0)
    target_lengths = torch.stack(target_lengths, dim=0)
    
    # Pad target sequences with 0 (which is CTC blank, but we only use actual lengths in loss)
    max_len = max(len(t) for t in targets)
    padded_targets = torch.zeros(len(targets), max_len, dtype=torch.long)
    for i, t in enumerate(targets):
        padded_targets[i, :len(t)] = t
        
    return images, padded_targets, target_lengths, words


def decode_predictions(log_probs, idx_to_char):
    """CTC greedy decoder."""
    # log_probs shape: (Seq_Len, Batch, Classes)
    # Get argmax class index at each time step
    preds = log_probs.argmax(dim=2) # (Seq_Len, Batch)
    preds = preds.transpose(0, 1) # (Batch, Seq_Len)
    
    decoded_words = []
    for pred in preds:
        tokens = []
        prev_token = None
        for token in pred:
            token = token.item()
            if token != 0: # 0 is CTC Blank
                if token != prev_token: # Collapse duplicates
                    tokens.append(token)
            prev_token = token
            
        # Convert tokens (1-based index) back to characters
        word = "".join(idx_to_char[t - 1] for t in tokens)
        decoded_words.append(word)
    return decoded_words


def train_crnn(dataset_name="mnist", epochs=5, batch_size=64, lr=0.001, subset_size=2000):
    print(f"--- Training CRNN Sequence Recognizer on {dataset_name.upper()} Words ---")
    
    # 1. Load char datasets and map characters
    char_train = CharacterDataset(dataset_name=dataset_name, train=True, download=True)
    char_test = CharacterDataset(dataset_name=dataset_name, train=False, download=True)
    
    chars, char_to_idx, idx_to_char = get_char_mapping(dataset_name)
    num_classes = len(chars)
    
    # 2. Build word datasets
    train_dataset = HandwrittenWordDataset(char_train, num_samples=subset_size)
    test_dataset = HandwrittenWordDataset(char_test, num_samples=int(subset_size * 0.2))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # 3. Setup CRNN model, CTC loss, optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN(num_classes=num_classes).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 4. Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0
        
        for batch_idx, (imgs, targets, target_lengths, words) in enumerate(train_loader):
            imgs = imgs.to(device)
            # targets is (B, Max_Word_Len)
            
            optimizer.zero_grad()
            
            # Forward pass: log probabilities of shape (Seq_Len=40, B, Classes+1)
            log_probs = model(imgs)
            
            # Sequence length of input features is 40
            input_lengths = torch.full((imgs.size(0),), 40, dtype=torch.long).to(device)
            
            # Calculate CTC Loss
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * imgs.size(0)
            total_samples += imgs.size(0)
            
        epoch_loss = running_loss / total_samples
        
        # Validation and decoding example
        model.eval()
        val_loss = 0.0
        val_samples = 0
        correct_words = 0
        
        with torch.no_grad():
            # Run one validation batch for evaluation and display
            for imgs, targets, target_lengths, words in test_loader:
                imgs = imgs.to(device)
                log_probs = model(imgs)
                input_lengths = torch.full((imgs.size(0),), 40, dtype=torch.long).to(device)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                val_loss += loss.item() * imgs.size(0)
                val_samples += imgs.size(0)
                
                # Decode predictions
                decoded = decode_predictions(log_probs, idx_to_char)
                for pred, gt in zip(decoded, words):
                    if pred == gt:
                        correct_words += 1
                        
        epoch_val_loss = val_loss / val_samples
        val_accuracy = correct_words / val_samples
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train CTC Loss: {epoch_loss:.4f} | Val CTC Loss: {epoch_val_loss:.4f} | Word Acc: {val_accuracy*100:.2f}%")
        
        # Display sample predictions
        if len(words) > 0:
            print(f"   Sample Predictions -> Target: {words[:3]} | Pred: {decoded[:3]}")
            
    # Save model
    os.makedirs("models", exist_ok=True)
    save_path = f"models/crnn_model_{dataset_name}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Successfully saved CRNN weights to {save_path}\n")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN or CRNN models.")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "crnn"], help="Model type to train")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "emnist"], help="Dataset to use")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--subset", type=int, default=10000, help="Train subset size (0 to disable)")
    
    args = parser.parse_args()
    
    if args.model == "cnn":
        train_cnn(
            dataset_name=args.dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            subset_size=args.subset
        )
    else:
        # CRNN subset size is usually smaller because word images are larger
        crnn_subset = 2000 if args.subset == 10000 else args.subset
        train_crnn(
            dataset_name=args.dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            subset_size=crnn_subset
        )
