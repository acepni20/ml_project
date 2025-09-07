import numpy as np
def rosenbrock_1d(x):
    return (1 - x) ** 2 + 0.1 * (x**2 - x) ** 2

def rosenbrock_2d(xy):
    x = xy[..., 0]
    y = xy[..., 1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def sin_1d(x, amp=1.0, freq=1.0, phase=0.0, bias=0.0):
    x = np.asarray(x)
    return amp * np.sin(freq * x + phase) + bias

def rosenbrock_1d(x):
    return (1 - x) ** 2 + 0.1 * (x**2 - x) ** 2

def sphere_2d(xy):
    """
    Sphere function: f(x,y) = x^2 + y^2
    Properties: Unimodal, Separable, Non-shifted, Convex
    Global minimum: f(0,0) = 0
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return x**2 + y**2

def shifted_sphere_2d(xy, shift_x=1.5, shift_y=-1.0):
    """
    Shifted Sphere function: f(x,y) = (x-shift_x)^2 + (y-shift_y)^2
    Properties: Unimodal, Separable, Shifted, Convex
    Global minimum: f(shift_x, shift_y) = 0
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return (x - shift_x)**2 + (y - shift_y)**2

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