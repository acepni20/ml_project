import numpy as np
import torch
def rosenbrock_1d(x):
    return (1 - x) ** 2 + 0.1 * (x**2 - x) ** 2

def rosenbrock_2d(xy):
    x = xy[..., 0]
    y = xy[..., 1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
def rosenbrock_nd(x):
    """
    N-dimensional Rosenbrock function
    f(x) = sum_{i=1}^{n-1} [100*(x_{i+1} - x_i^2)^2 + (1-x_i)^2]
    """
    if x.dim() == 1:
        x = x.unsqueeze(0)
    
    x_curr = x[..., :-1]  # All except last dimension
    x_next = x[..., 1:]   # All except first dimension
    return torch.sum((1 - x_curr)**2 + 100 * (x_next - x_curr**2)**2, dim=-1)

def sin_1d(x, amp=1.0, freq=1.0, phase=0.0, bias=0.0):
    x = np.asarray(x)
    return amp * np.sin(freq * x + phase) + bias



def sphere_2d(xy):
    """
    Sphere function: f(x,y) = x^2 + y^2
    Properties: Unimodal, Separable, Non-shifted, Convex
    Global minimum: f(0,0) = 0
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return x**2 + y**2
# N-D version:
def sphere_nd(x):
    return torch.sum(x**2, dim=-1) 

def shifted_sphere_2d(xy, shift_x=1.5, shift_y=-1.0):
    """
    Shifted Sphere function: f(x,y) = (x-shift_x)^2 + (y-shift_y)^2
    Properties: Unimodal, Separable, Shifted, Convex
    Global minimum: f(shift_x, shift_y) = 0
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return (x - shift_x)**2 + (y - shift_y)**2

def shifted_sphere_nd(x, shift=None):
    """
    N-dimensional Shifted Sphere function
    f(x) = sum_{i=1}^n (x_i - shift_i)^2
    Properties: Unimodal, Separable, Shifted, Convex
    Global minimum: f(shift) = 0
    """
    if shift is None:
        # Default shift: [1.5, -1.0, 0.5, -0.5, ...] pattern
        shift = torch.ones_like(x)
        shift[..., 0] = 1.5
        if x.shape[-1] > 1:
            shift[..., 1] = -1.0
        if x.shape[-1] > 2:
            shift[..., 2:] = torch.tensor([0.5, -0.5] * ((x.shape[-1] - 2) // 2 + 1))[:x.shape[-1] - 2]
    
    return torch.sum((x - shift)**2, dim=-1)

def ackley_2d(xy):
    """
    Ackley function: Complex multimodal function
    Properties: Multimodal, Non-separable, Non-shifted, Non-convex
    Global minimum: f(0,0) = 0
    """
    x = xy[..., 0]
    y = xy[..., 1]
    a, b, c = 20, 0.2, 2*np.pi
    
    term1 = -a * np.exp(-b * np.sqrt(0.5 * (x**2 + y**2)))
    term2 = -np.exp(0.5 * (np.cos(c*x) + np.cos(c*y)))
    
    return term1 + term2 + a + np.e

# N-dimensional versions
def sphere_nd(x):
    """
    N-dimensional Sphere function: f(x) = sum(x_i^2)
    Properties: Unimodal, Separable, Non-shifted, Convex
    Global minimum: f(0, ..., 0) = 0
    """
    return np.sum(x**2, axis=-1)

def shifted_sphere_nd(x, shift=None):
    """
    N-dimensional Shifted Sphere function: f(x) = sum((x_i - shift_i)^2)
    Properties: Unimodal, Separable, Shifted, Convex
    Global minimum: f(shift) = 0
    """
    if shift is None:
        # Default shifts for each dimension
        shift = np.array([1.5, -1.0, 0.8])[:x.shape[-1]]
    shift = np.asarray(shift)
    return np.sum((x - shift)**2, axis=-1)

def ackley_nd(x):
    """
    N-dimensional Ackley function
    Properties: Multimodal, Non-separable, Non-shifted, Non-convex
    Global minimum: f(0, ..., 0) = 0
    """
    x = np.asarray(x)
    d = x.shape[-1]  # dimensionality
    a, b, c = 20, 0.2, 2*np.pi
    
    sum_sq = np.sum(x**2, axis=-1)
    sum_cos = np.sum(np.cos(c * x), axis=-1)
    
    term1 = -a * np.exp(-b * np.sqrt(sum_sq / d))
    term2 = -np.exp(sum_cos / d)
    
    return term1 + term2 + a + np.e

def rosenbrock_nd(x):
    """
    N-dimensional Rosenbrock function
    Properties: Non-convex, Non-separable, Unimodal (but banana-shaped valley)
    Global minimum: f(1, ..., 1) = 0
    """
    x = np.asarray(x)
    return np.sum(100.0 * (x[..., 1:] - x[..., :-1]**2)**2 + (1 - x[..., :-1])**2, axis=-1)

# eMPC Controller Integration 
def empc_2d(xy):
    """
    eMPC Controller as benchmark function (FAIR VERSION)
    Input: [position, velocity] pairs  
    Output: optimal control actions
    Properties: Piecewise-linear, 157 regions, Real control system
    
    Note: Returns NaN for invalid regions - use with rejection sampling!
    """
    from eMPC_di import eMPC_di
    
    # Handle both single points and batches
    if xy.ndim == 1:
        xy = xy.reshape(1, -1)
    
    results = []
    for i in range(xy.shape[0]):
        state = xy[i].astype(np.float64)  # [position, velocity]
        try:
            control, region = eMPC_di(state)
            if region > 0 and not np.isnan(control[0]):  # Valid region and not NaN
                results.append(float(control[0]))
            else:  # Invalid region - return NaN (will be handled by rejection sampling)
                results.append(np.nan)
        except Exception:
            # Any error -> invalid point
            results.append(np.nan)
    
    return np.array(results)

def empc_generate_samples(n_samples, domain_range=5.0, max_attempts=None, seed=42):
    """
    Generate eMPC samples using rejection sampling - convenience function
    
    This is a wrapper around the eMPC function to generate valid training data
    """
    from eMPC_di import eMPC_di
    
    np.random.seed(seed)
    valid_x = []
    valid_y = []
    attempts = 0
    max_attempts = max_attempts or (n_samples * 20)
    
    while len(valid_x) < n_samples and attempts < max_attempts:
        # Sample random point from domain
        candidate_x = np.random.uniform(-domain_range, domain_range, 2)
        
        try:
            # Evaluate eMPC function
            control_output, region = eMPC_di(candidate_x)
            
            # Accept if valid (region > 0 and not NaN)
            if region > 0 and not np.isnan(control_output[0]):
                valid_x.append(candidate_x.copy())
                valid_y.append(control_output[0])
            
        except Exception:
            # Invalid point - reject
            pass
        
        attempts += 1
    
    acceptance_rate = len(valid_x) / attempts * 100 if attempts > 0 else 0
    return np.array(valid_x), np.array(valid_y), acceptance_rate

def empc_nd(x):
    """
    N-dimensional eMPC (only works for 2D, but follows nd convention)
    For compatibility with nd experiments
    
    Note: Use with rejection sampling to handle NaN values properly!
    """
    if x.shape[-1] != 2:
        raise ValueError(f"eMPC only supports 2D input, got {x.shape[-1]}D")
    return empc_2d(x)
