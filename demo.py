import torch
import numpy as np
from dataset import CharacterDataset, HandwrittenWordDataset, get_char_mapping
from models import DigitCharCNN, CRNN
from train import decode_predictions

def main():
    print("==================================================")
    print("      HANDWRITTEN CHARACTER RECOGNITION DEMO      ")
    print("==================================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Set seed for reproducibility of demo output
    np.random.seed(42)
    torch.manual_seed(42)
    
    # ----------------- Part 1: CNN Single Character Inference -----------------
    print("--- 1. Testing Single Digit Recognition (CNN) ---")
    dataset_name = "mnist"
    chars, char_to_idx, idx_to_char = get_char_mapping(dataset_name)
    num_classes = len(chars)
    
    # Load CNN
    cnn = DigitCharCNN(num_classes=num_classes).to(device)
    cnn_path = f"models/cnn_model_{dataset_name}.pth"
    cnn.load_state_dict(torch.load(cnn_path, map_location=device))
    cnn.eval()
    
    # Load test character dataset
    test_char_data = CharacterDataset(dataset_name=dataset_name, train=False, download=False)
    
    # Take 5 random test samples and predict
    print(f"Loaded {len(test_char_data)} test characters.")
    print("Evaluating 5 random samples:")
    
    correct = 0
    for i in range(5):
        idx = np.random.randint(0, len(test_char_data))
        img, label, char = test_char_data[idx]
        img = img.unsqueeze(0).to(device) # Shape: (1, 1, 28, 28)
        
        with torch.no_grad():
            output = cnn(img)
            probs = torch.nn.functional.softmax(output, dim=1).squeeze(0).numpy()
            pred = np.argmax(probs)
            confidence = probs[pred]
            
        is_correct = pred == label
        if is_correct:
            correct += 1
            
        print(f"Sample {i+1} -> Actual Digit: '{char}' | Predicted: '{chars[pred]}' | Confidence: {confidence*100:.2f}% | {'[CORRECT]' if is_correct else '[INCORRECT]'}")
        
    print(f"Single Digit Accuracy on these samples: {correct/5*100:.1f}%\n")
    
    # ----------------- Part 2: CRNN Word Recognition Inference -----------------
    print("--- 2. Testing Sequence / Word Recognition (CRNN) ---")
    crnn = CRNN(num_classes=num_classes).to(device)
    crnn_path = f"models/crnn_model_{dataset_name}.pth"
    crnn.load_state_dict(torch.load(crnn_path, map_location=device))
    crnn.eval()
    
    # Load test sequence dataset
    word_dataset = HandwrittenWordDataset(test_char_data, num_samples=10, min_len=4, max_len=6)
    
    print("Evaluating 3 synthetic word/number sequences:")
    for i in range(3):
        word_img, targets, _, word_str = word_dataset[i]
        word_img = word_img.unsqueeze(0).to(device) # Shape: (1, 1, 32, 160)
        
        with torch.no_grad():
            log_probs = crnn(word_img) # Shape: (40, 1, num_classes + 1)
            
        # Decode
        decoded = decode_predictions(log_probs, idx_to_char)
        pred_str = decoded[0]
        
        print(f"Sequence {i+1} -> Ground Truth Label: '{word_str}' | CRNN Prediction: '{pred_str}' | {'[MATCH]' if pred_str == word_str else '[MISMATCH]'}")
        
    print("\nNote: CRNN models require longer training on multiple epochs to achieve high word accuracy.")
    print("You can run the interactive Streamlit app to draw characters and see real-time predictions:")
    print("  streamlit run app.py")
    print("==================================================")

if __name__ == "__main__":
    main()
