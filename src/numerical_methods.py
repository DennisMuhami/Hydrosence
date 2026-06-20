import numpy as np

# --- 1. ROOT FINDING METHODS ---

def bisection_method(f, a, b, tol=1e-5, max_iter=100):
    """Finds roots by repeatedly cutting an interval in half."""
    if f(a) * f(b) >= 0:
        return None, 0, []
    
    history = []
    for i in range(max_iter):
        c = (a + b) / 2.0
        fc = f(c)
        history.append(c)
        
        if abs(fc) < tol or (b - a) / 2.0 < tol:
            return c, i + 1, history
            
        if f(a) * fc < 0:
            b = c
        else:
            a = c
    return c, max_iter, history

def newton_raphson(f, df, x0, tol=1e-5, max_iter=100):
    """Finds roots using tangent line intersections (requires derivative)."""
    x = x0
    history = [x]
    for i in range(max_iter):
        derivative = df(x)
        if derivative == 0:
            break
        x_new = x - f(x) / derivative
        history.append(x_new)
        
        if abs(x_new - x) < tol:
            return x_new, i + 1, history
        x = x_new
    return x, max_iter, history

def secant_method(f, x0, x1, tol=1e-5, max_iter=100):
    """Finds roots approximating derivatives using two starting points."""
    history = [x0, x1]
    for i in range(max_iter):
        f_x0 = f(x0)
        f_x1 = f(x1)
        if f_x1 - f_x0 == 0:
            break
            
        x_new = x1 - f_x1 * (x1 - x0) / (f_x1 - f_x0)
        history.append(x_new)
        
        if abs(x_new - x1) < tol:
            return x_new, i + 1, history
        x0, x1 = x1, x_new
    return x1, max_iter, history


# --- 2. NUMERICAL INTEGRATION ---

def trapezoidal_rule(y_vals, dx):
    """Approximates total area under a curve using trapezoids."""
    return (dx / 2.0) * (y_vals[0] + 2 * np.sum(y_vals[1:-1]) + y_vals[-1])

def simpsons_rule(y_vals, dx):
    """Approximates area using parabolic arcs (requires odd number of points)."""
    n = len(y_vals) - 1
    if n % 2 != 0:
        # Fallback adjustment for safe engineering execution
        return trapezoidal_rule(y_vals, dx)
    
    total = y_vals[0] + y_vals[-1]
    total += 4 * np.sum(y_vals[1:-1:2])
    total += 2 * np.sum(y_vals[2:-2:2])
    return (dx / 3.0) * total


# --- 3. LINEAR SYSTEM SOLVER (LU DECOMPOSITION) ---

def lu_decomposition(A, b):
    """Splits matrix into Lower and Upper matrices to solve Ax = b."""
    n = len(A)
    L = np.zeros((n, n))
    U = np.zeros((n, n))
    
    # Doolittle Algorithm loop structure
    for i in range(n):
        L[i][i] = 1.0
        for j in range(i, n):
            U[i][j] = A[i][j] - sum(L[i][k] * U[k][j] for k in range(i))
        for j in range(i + 1, n):
            L[j][i] = (A[j][i] - sum(L[j][k] * U[k][i] for k in range(i))) / U[i][i]
            
    # Forward Substitution: Ly = b
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - sum(L[i][k] * y[k] for k in range(i))
        
    # Backward Substitution: Ux = y
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(U[i][k] * x[k] for k in range(i + 1, n))) / U[i][i]
        
    return x