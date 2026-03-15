import torch
import torch.nn as nn
import numpy as np

class LSTMModel(nn.Module):
    """
    Long Short-Term Memory (LSTM) network designed for sequential/time-series data.
    Excellent for predicting future ride demand based on past sequences.
    """
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM Layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        # Fully connected layer
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).requires_grad_()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).requires_grad_()
        
        # Forward propagate LSTM
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # Decode hidden state of last time step
        out = self.fc(out[:, -1, :])
        return out

if __name__ == "__main__":
    # Simulating a training loop for demand series prediction
    seq_length = 10
    input_dim = 1
    hidden_dim = 32
    output_dim = 1
    
    model = LSTMModel(input_dim, hidden_dim, 2, output_dim)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Dummy data [batch_size, sequence_length, features]
    X = torch.randn(100, seq_length, input_dim)
    y = torch.randn(100, output_dim)
    
    # Train step
    model.train()
    optimizer.zero_grad()
    predictions = model(X)
    loss = criterion(predictions, y)
    loss.backward()
    optimizer.step()
    
    print(f"LSTM initialized and 1 training step performed, Loss: {loss.item():.4f}")
