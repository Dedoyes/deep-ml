import torch
import torch.nn.functional as F

def simple_conv2d(input_matrix: torch.Tensor, kernel: torch.Tensor, padding: int, stride: int) -> torch.Tensor:
    """
    Perform a 2D convolution on a single-channel input using PyTorch's built-in conv2d.
    input_matrix: 2D tensor (H, W)
    kernel: 2D tensor (kH, kW)
    padding: int, zero-padding on all sides
    stride: int, stride of the convolution
    """
    # Hint: conv2d expects input of shape (N, C, H, W) and weight of shape (out_channels, in_channels, kH, kW)
    X = torch.as_tensor(input_matrix, dtype=torch.float32)
    K = torch.as_tensor(kernel, dtype=torch.float32)
    H, W = X.shape
    KH, KW = K.shape
    X = F.pad(
        X,
        (padding, padding, padding, padding),
        value=0
    )
    OH = (H + 2 * padding - KH) // stride + 1
    OW = (W + 2 * padding - KW) // stride + 1
    output = torch.zeros((OH, OW))
    for i in range(OH):
        for j in range(OW):
            row = i * stride
            col = j * stride
            region = X[
                row:row + KH,
                col:col + KW
            ]
            output[i, j] = (region * K).sum()
    return output
    pass