import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initializes the RNN with random weights and zero biases using PyTorch modules.
        """
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn_cell = nn.RNNCell(input_size, hidden_size, nonlinearity='tanh')
        self.fc = nn.Linear(hidden_size, output_size)
        self.h = torch.zeros((hidden_size, 1), dtype=torch.float32)
        self.h.requires_grad_(True)

        # Initialize weights with small random values (std=0.01) and zero biases
        nn.init.normal_(self.rnn_cell.weight_ih, mean=0.0, std=0.01)
        nn.init.normal_(self.rnn_cell.weight_hh, mean=0.0, std=0.01)
        nn.init.zeros_(self.rnn_cell.bias_ih)
        nn.init.zeros_(self.rnn_cell.bias_hh)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc.bias)

        self.optimizer = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the RNN for a given sequence of inputs.
        """
        h = torch.zeros(self.hidden_size, dtype=torch.float32)
        h.requires_grad_(True)
        outputs = []
        for i in range (x.shape[0]):
            h = self.rnn_cell(x[i], h)
            y = self.fc(h)
            outputs.append(y)
        return torch.stack(outputs, dim=0).unsqueeze(-1)
        pass

    def backward(self, x: torch.Tensor, y: torch.Tensor, learning_rate: float) -> None:
        """
        Backpropagation through time to adjust weights based on error gradient.
        Loss: 0.5 * sum of squared errors over all time steps, followed by one plain SGD step
        (no momentum) on every parameter of self.rnn_cell and self.fc.
        """
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=learning_rate
        )
        self.optimizer.zero_grad()
        predictions = self.forward(x)
        loss = 0.5 * ((predictions - y.reshape_as(predictions)) ** 2).sum()
        loss.backward()
        self.optimizer.step()
        pass