import numpy as np

def rosenbrock_1d(x):
    return (1 - x) ** 2 + 0.1 * (x**2 - x) ** 2

def rosenbrock_2d(xy):
    x = xy[..., 0]
    y = xy[..., 1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def sphere_2d(xy):
    """
    Sphere function: f(x,y) = x^2 + y^2
    Properties: Unimodal, Separable, Non-shifted, Convex
    Global minimum: f(0,0) = 0
    Domain: typically [-5.12, 5.12]^2
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return x**2 + y**2

def shifted_sphere_2d(xy, shift_x=1.5, shift_y=-1.0):
    """
    Shifted Sphere function: f(x,y) = (x-shift_x)^2 + (y-shift_y)^2
    Properties: Unimodal, Separable, Shifted, Convex
    Global minimum: f(shift_x, shift_y) = 0
    Default shifts: x=1.5, y=-1.0
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return (x - shift_x)**2 + (y - shift_y)**2

def ackley_2d(xy):
    """
    Ackley function: Complex multimodal function
    Properties: Multimodal, Non-separable, Non-shifted, Non-convex
    Global minimum: f(0,0) = 0
    Domain: typically [-32.768, 32.768]^2, but [-5, 5]^2 for our tests
    """
    x = xy[..., 0]
    y = xy[..., 1]
    a, b, c = 20, 0.2, 2*np.pi
    
    # Term 1: -a * exp(-b * sqrt(mean(x^2 + y^2)))
    term1 = -a * np.exp(-b * np.sqrt(0.5 * (x**2 + y**2)))
    
    # Term 2: -exp(mean(cos(c*x) + cos(c*y)))
    term2 = -np.exp(0.5 * (np.cos(c*x) + np.cos(c*y)))
    
    return term1 + term2 + a + np.e

def sin_1d(x, amp=1.0, freq=1.0, phase=0.0, bias=0.0):
    x = np.asarray(x)
    return amp * np.sin(freq * x + phase) + bias
