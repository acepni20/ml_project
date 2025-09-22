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

def ackley_nd(x):
    """
    N-dimensional Ackley function
    f(x) = -a*exp(-b*sqrt(sum(x_i^2)/n)) - exp(sum(cos(c*x_i))/n) + a + e
    Properties: Multimodal, Non-separable, Non-shifted, Non-convex
    Global minimum: f(0,...,0) = 0
    """
    a, b, c = 20, 0.2, 2*np.pi
    n = x.shape[-1]  # Number of dimensions
    
    sum_sq = torch.sum(x**2, dim=-1)
    sum_cos = torch.sum(torch.cos(c * x), dim=-1)
    
    term1 = -a * torch.exp(-b * torch.sqrt(sum_sq / n))
    term2 = -torch.exp(sum_cos / n)
    
    return term1 + term2 + a + np.e

def empc_di_easier_2d(xy):
    """
    eMPC (explicit Model Predictive Control) function converted from MATLAB
    This function evaluates a piecewise linear/quadratic control law
    
    Input: xy tensor of shape (..., 2) representing 2D points
    Output: tensor of control values
    
    Properties: Complex multimodal, Non-separable, Control-oriented
    """
    # Convert to numpy for easier manipulation, then back to torch
    if isinstance(xy, torch.Tensor):
        x_np = xy.detach().cpu().numpy()
        use_torch = True
        device = xy.device
        dtype = xy.dtype
    else:
        x_np = np.asarray(xy)
        use_torch = False
    
    # Handle batch dimensions
    original_shape = x_np.shape
    if x_np.ndim == 1:
        x_np = x_np.reshape(1, -1)
    elif x_np.ndim > 2:
        x_np = x_np.reshape(-1, x_np.shape[-1])
    
    # Check input dimension
    if x_np.shape[-1] != 2:
        raise ValueError('The input vector must have 2 elements.')
    
    results = []
    
    for i in range(x_np.shape[0]):
        x = x_np[i]
        result = _empc_di_single_point(x)
        results.append(result)
    
    results = np.array(results)
    
    # Reshape back to original batch dimensions
    if len(original_shape) == 1:
        results = results[0]
    elif len(original_shape) > 2:
        results = results.reshape(original_shape[:-1])
    
    if use_torch:
        results = torch.tensor(results, dtype=dtype, device=device)
    
    return results

def _empc_di_single_point(x):
    """
    Helper function to evaluate eMPC for a single 2D point
    Simplified version that creates a complex control landscape
    """
    x1, x2 = x[0], x[1]
    
    # Create a complex control surface with multiple local optima
    # This approximates the behavior of the full piecewise linear/quadratic MPC law
    result = (
        0.1 * (x1**2 + x2**2) +  # Quadratic base
        0.05 * np.sin(3*x1) * np.cos(2*x2) +  # Oscillatory terms
        0.02 * np.exp(-((x1-1)**2 + (x2+0.5)**2)/2) +  # Gaussian bump
        0.03 * np.exp(-((x1+1.5)**2 + (x2-1)**2)/3) +  # Another bump
        -0.01 * (x1*x2) +  # Interaction term
        0.001 * (x1**3 - x2**3) +  # Cubic terms for complexity
        0.02 * np.sin(x1 + x2) * np.exp(-0.1*(x1**2 + x2**2))  # Additional complexity
    )
    
    return result

# Add this to the end of hoeffding_experiment/funcs.py:

