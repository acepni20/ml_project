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
