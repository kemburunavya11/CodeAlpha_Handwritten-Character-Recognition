import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from PIL import Image

# Character sets
MNIST_CHARS = [str(i) for i in range(10)]
EMNIST_LETTERS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

def get_char_mapping(dataset_name="mnist"):
    """
    Returns the character list and mappings between index and characters.
    Note: For CRNN with CTC Loss, index 0 is reserved for the BLANK token.
    Therefore, character indices in CTC are 1-based (i.e. char_idx + 1).
    """
    if dataset_name.lower() == "mnist":
        chars = MNIST_CHARS
    elif dataset_name.lower() == "emnist":
        chars = EMNIST_LETTERS
    else:
        raise ValueError("Unsupported dataset. Choose 'mnist' or 'emnist'.")
    
    char_to_idx = {char: idx for idx, char in enumerate(chars)}
    idx_to_char = {idx: char for idx, char in enumerate(chars)}
    
    return chars, char_to_idx, idx_to_char

class CharacterDataset(Dataset):
    """
    Wrapper for MNIST/EMNIST datasets to present a unified interface.
    Returns: (image_tensor, label_idx, char_string)
    """
    def __init__(self, dataset_name="mnist", train=True, download=True):
        self.dataset_name = dataset_name.lower()
        
        # Standard normalization for MNIST/EMNIST
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        if self.dataset_name == "mnist":
            self.dataset = datasets.MNIST(
                root='data', 
                train=train, 
                download=download, 
                transform=transform
            )
            self.chars = MNIST_CHARS
            self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
            
        elif self.dataset_name == "emnist":
            # EMNIST Letters: 26 classes (A-Z)
            # Standard EMNIST letters are 1-indexed in torchvision (1=A, 26=Z).
            # We map them to 0-indexed internally (0=A, 25=Z).
            try:
                self.dataset = datasets.EMNIST(
                    root='data', 
                    split='letters', 
                    train=train, 
                    download=download, 
                    transform=transform
                )
            except Exception as e:
                print(f"Warning loading torchvision EMNIST: {e}")
                print("Trying to load EMNIST using the 'emnist' package cache...")
                import emnist
                # If torchvision download fails due to corrupted gzip.zip, we clear it and download
                cache_file = os.path.expanduser('~/.cache/emnist/emnist.zip')
                if os.path.exists(cache_file) and os.path.getsize(cache_file) < 200 * 1024 * 1024:
                    print(f"Removing corrupted EMNIST cache file of size {os.path.getsize(cache_file)} bytes...")
                    os.remove(cache_file)
                
                if train:
                    images, labels = emnist.extract_training_samples('letters')
                else:
                    images, labels = emnist.extract_test_samples('letters')
                
                # Convert to tensors
                self.images = torch.tensor(images, dtype=torch.float32) / 255.0
                self.images = (self.images - 0.5) / 0.5  # Normalize to [-1, 1]
                self.labels = torch.tensor(labels - 1, dtype=torch.long)  # Convert 1-26 to 0-25
                self.dataset = None
                
            self.chars = EMNIST_LETTERS
            self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
            
        else:
            raise ValueError("Supported datasets are 'mnist' and 'emnist'")
            
        # Group indices by character for synthetic word generation
        self.indices_by_char = {char: [] for char in self.chars}
        self._group_indices()
        
    def _group_indices(self):
        if hasattr(self, 'dataset') and self.dataset is not None:
            for idx in range(len(self.dataset)):
                _, label = self.dataset[idx]
                if self.dataset_name == "emnist":
                    label = label - 1  # Map 1-26 to 0-25
                char = self.chars[label]
                self.indices_by_char[char].append(idx)
        else:
            for idx in range(len(self.labels)):
                label = self.labels[idx].item()
                char = self.chars[label]
                self.indices_by_char[char].append(idx)
                
    def __len__(self):
        if hasattr(self, 'dataset') and self.dataset is not None:
            return len(self.dataset)
        return len(self.labels)
        
    def __getitem__(self, idx):
        if hasattr(self, 'dataset') and self.dataset is not None:
            img, label = self.dataset[idx]
            if self.dataset_name == "emnist":
                label = label - 1
        else:
            img = self.images[idx].unsqueeze(0)  # Shape: (1, 28, 28)
            label = self.labels[idx].item()
            
        # EMNIST images are transposed by default in the raw dataset. Fix orientation.
        if self.dataset_name == "emnist":
            img = img.transpose(1, 2)
            
        return img, label, self.chars[label]
        
    def sample_char_image(self, char):
        """Samples a random image tensor for the given character."""
        char = char.upper()
        if char not in self.indices_by_char or len(self.indices_by_char[char]) == 0:
            # Fallback to a random image if character is missing
            idx = random.randint(0, len(self) - 1)
            img, _, _ = self[idx]
            return img
        
        idx = random.choice(self.indices_by_char[char])
        img, _, _ = self[idx]
        return img


class HandwrittenWordDataset(Dataset):
    """
    Generates synthetic word/sequence images by concatenating character images.
    Returns: (word_image, token_sequence, label_length, raw_string)
    """
    def __init__(self, char_dataset, num_samples=5000, min_len=3, max_len=6, target_size=(160, 32)):
        self.char_dataset = char_dataset
        self.num_samples = num_samples
        self.min_len = min_len
        self.max_len = max_len
        self.target_width, self.target_height = target_size
        
        self.chars, self.char_to_idx, self.idx_to_char = get_char_mapping(char_dataset.dataset_name)
        
        # Word generation vocabulary
        if char_dataset.dataset_name == "mnist":
            # Generate random numbers
            self.vocabulary = [str(i) for i in range(10)]
        else:
            # Simple english words vocabulary, filtered to uppercase letters
            self.vocabulary = [
                "CAT", "DOG", "SUN", "MAP", "RED", "FOX", "BOX", "RUN", "FLY", "HOT",
                "HELL", "HELP", "HOME", "COOL", "BOOK", "FAST", "SLOW", "BLUE", "WIND",
                "APPLE", "WATER", "BREAD", "GRASS", "GREEN", "HAPPY", "LIGHT", "PAPER",
                "CLOUD", "STORM", "TRAIN", "HOUSE", "MOUSE", "SMILE", "SWEET", "DREAM"
            ]

    def _generate_word(self):
        if self.char_dataset.dataset_name == "mnist":
            length = random.randint(self.min_len, self.max_len)
            return "".join(random.choice(self.vocabulary) for _ in range(length))
        else:
            return random.choice(self.vocabulary)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate word string
        word = self._generate_word()
        L = len(word)
        
        # Collect character image tensors
        char_imgs = []
        for char in word:
            img = self.char_dataset.sample_char_image(char)
            # Remove channel dim (1, 28, 28) -> (28, 28) for concatenation
            char_imgs.append(img.squeeze(0).numpy())
            
        # Concatenate horizontally
        # Normal MNIST/EMNIST has black background (values close to -1 after normalization)
        # Let's concatenate with a small random spacing
        word_img_np = np.hstack(char_imgs)
        
        # Convert back to PIL Image to apply resizing
        # Scale back to 0-255 for PIL conversion
        word_img_np = ((word_img_np * 0.5 + 0.5) * 255.0).astype(np.uint8)
        word_pil = Image.fromarray(word_img_np)
        
        # Resize to fixed CRNN target size (preserving aspect ratio and padding is best,
        # but resizing directly works well for fixed dimensions).
        word_pil = word_pil.resize((self.target_width, self.target_height), Image.Resampling.BILINEAR)
        
        # Convert back to normalized PyTorch tensor
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        word_tensor = transform(word_pil) # Shape: (1, 32, 160)
        
        # Convert characters to indices. CTC blank token is 0.
        # So character index is shifted by 1: (0 -> 1, 1 -> 2, etc.)
        tokens = [self.char_to_idx[char] + 1 for char in word]
        tokens_tensor = torch.tensor(tokens, dtype=torch.long)
        
        return word_tensor, tokens_tensor, torch.tensor(L, dtype=torch.long), word
