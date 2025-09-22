import numpy as np
import torch

def get_function_by_name(function_name: str):
    """
    Get function by name for dynamic function selection
    """
    function_mapping = {
        'rosenbrock': rosenbrock_2d,
        'rosenbrock_1d': rosenbrock_1d,
        'rosenbrock_2d': rosenbrock_2d,
        'rosenbrock_nd': rosenbrock_nd,
        'sphere': sphere_2d,
        'sphere_2d': sphere_2d,
        'sphere_nd': sphere_nd,
        'shifted_sphere': shifted_sphere_2d,
        'shifted_sphere_2d': shifted_sphere_2d,
        'ackley': ackley_2d,
        'ackley_2d': ackley_2d,
        'ackley_nd': ackley_nd,
        'sin_1d': sin_1d
    }
    
    if function_name in function_mapping:
        return function_mapping[function_name]
    else:
        available_functions = list(function_mapping.keys())
        raise ValueError(f"Unknown function '{function_name}'. Available functions: {available_functions}")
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