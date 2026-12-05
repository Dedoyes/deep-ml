import torch

def relu(z: float) -> torch.Tensor:
    """
    Implements the ReLU activation function using PyTorch.
    
    Args:
        z: A float input value.
    
    Returns:
        A torch.Tensor with ReLU applied (max(0, z)).
    """
    # Your code here
    if z > 0:
        return torch.as_tensor(z, dtype=torch.float32)
    else:
        return torch.tensor(0, dtype=torch.float32)
    pass
