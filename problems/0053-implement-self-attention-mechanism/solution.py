import torch
import torch.nn.functional as F 

def self_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product self-attention.

    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)

    Returns:
        Attention output of shape (seq_len, d_v)
    """
    # Your code here
    seq_len, d_k = Q.shape
    return F.softmax(Q @ K.T / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))) @ V
    pass