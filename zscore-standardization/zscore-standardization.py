import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    # Write code here
       
    mean = np.mean(X, keepdims=True, axis=axis)
    std = np.std(X, keepdims=True, axis=axis)
    safe_std = np.where(std > eps, std, 1.0)
    z = (X - mean) / safe_std
    z = np.where(std > eps, z, 0.0)
    return z