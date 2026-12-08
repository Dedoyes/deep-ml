import torch

def kl_divergence_normal(mu_p, sigma_p, mu_q, sigma_q) -> torch.Tensor:
    """
    Compute the KL divergence between two normal distributions P and Q.
    
    Args:
        mu_p: Mean of distribution P
        sigma_p: Standard deviation of distribution P
        mu_q: Mean of distribution Q
        sigma_q: Standard deviation of distribution Q
    
    Returns:
        torch.Tensor: KL divergence KL(P || Q)
    """
    mp = torch.as_tensor(mu_p, dtype=torch.float32)
    sp = torch.as_tensor(sigma_p, dtype=torch.float32)
    mq = torch.as_tensor(mu_q, dtype=torch.float32)
    sq = torch.as_tensor(sigma_q, dtype=torch.float32)
    return torch.log(sq) - torch.log(sp) + (sp ** 2 + (mp - mq) ** 2) / (2 * sq ** 2) - 0.5