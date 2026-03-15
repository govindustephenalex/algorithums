import torch
import torch.nn as nn

class CNNModel(nn.Module):
    """
    Convolutional Neural Network (CNN) architecture using PyTorch.
    Commonly used for Advanced Predictions visually processing mapping data
    or analyzing complex 2D traffic grids into robust spatial features.
    """
    def __init__(self, num_classes=10):
        super(CNNModel, self).__init__()
        
        # Taking a 1-channel image matrix (e.g. grayscale traffic heat map 28x28)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        
        # By formula downsampling from 28->14->7 (if 28x28 input with 2x MaxPool2d pooling layers)
        self.fc = nn.Linear(32 * 7 * 7, num_classes)
        
    def forward(self, x):
        # Convolution Layer 1
        out = self.conv1(x)
        out = self.relu(out)
        out = self.maxpool(out)
        
        # Convolution Layer 2
        out = self.conv2(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        # Flatten and Fully Connected Layer
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        
        return out

if __name__ == "__main__":
    print("Initializing a mock Convolutional Neural Network (CNN)...")
    model = CNNModel(num_classes=5)
    
    # Forward pass mock
    # Batch=10, Channel=1, W=28, H=28 (common dummy map input representation)
    dummy_input = torch.randn(10, 1, 28, 28)
    preds = model(dummy_input)
    
    print(f"CNN Model Output Shape (Batch Size x Num Classes): {preds.shape}")
