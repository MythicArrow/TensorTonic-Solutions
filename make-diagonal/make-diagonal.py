import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, N).
    """
    # Write code here
    
    values = np.array(v)
    matrix = np.zeros((values.size, values.size), dtype=values.dtype)
    matrix[np.arange(values.size), np.arange(values.size)] = values
    
    return matrix
    