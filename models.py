import torch
import torch.nn as nn

class DigitCharCNN(nn.Module):
    """
    Standard CNN architecture for single-character and digit classification.
    Takes input of shape (B, 1, 28, 28) and outputs logits of shape (B, num_classes).
    """
    def __init__(self, num_classes=10):
        super(DigitCharCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: (32, 14, 14)
            nn.Dropout2d(0.2),
            
            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: (64, 7, 7)
            nn.Dropout2d(0.2)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        logits = self.classifier(x)
        return logits


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for end-to-end word recognition.
    Takes input image of shape (B, 1, 32, 160).
    Reduces height to 1 and width to 40 visual feature columns (time steps).
    Processes with a Bidirectional LSTM and predicts class tokens (with CTC Blank at index 0).
    """
    def __init__(self, num_classes, hidden_size=128, num_rnn_layers=2):
        super(CRNN, self).__init__()
        
        # CNN Feature Extractor
        # Input: (B, 1, 32, 160)
        self.cnn = nn.Sequential(
            # Conv block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Shape: (B, 32, 16, 80)
            
            # Conv block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Shape: (B, 64, 8, 40)
            
            # Conv block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            # Reduce height, keep width
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)), # Shape: (B, 128, 4, 40)
            
            # Conv block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            # Reduce height to 1, keep width
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)), # Shape: (B, 256, 1, 40)
        )
        
        # Recurrent Sequence Model
        # Input shape to RNN must be (Seq_Len, Batch, Input_Size)
        # Input_Size is the number of channels (256)
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=num_rnn_layers,
            bidirectional=True,
            dropout=0.25 if num_rnn_layers > 1 else 0.0
        )
        
        # Project bidir LSTM outputs (hidden_size * 2) to class space
        # CTC loss requires an extra class for the BLANK token (placed at index 0)
        self.linear = nn.Linear(hidden_size * 2, num_classes + 1)
        
    def forward(self, x):
        # 1. Feature extraction
        features = self.cnn(x) # (B, 256, 1, W_seq) where W_seq = 40
        
        # 2. Map-to-Sequence (reformat dimensions for RNN)
        features = features.squeeze(2) # (B, 256, W_seq)
        features = features.permute(2, 0, 1) # (W_seq, B, 256)
        
        # 3. RNN sequence modeling
        rnn_out, _ = self.rnn(features) # (W_seq, B, hidden_size * 2)
        
        # 4. Dense projection & LogSoftmax
        # Output shape: (W_seq, B, num_classes + 1)
        logits = self.linear(rnn_out)
        
        # We return log probabilities for PyTorch CTCLoss
        return nn.functional.log_softmax(logits, dim=2)
