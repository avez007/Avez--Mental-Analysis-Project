import torch

def get_device():
    """Returns the primary device (CUDA/MPS/CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Check for MPS (Apple Silicon) if needed, though usually just 'cpu' backup
    return torch.device("cpu")
