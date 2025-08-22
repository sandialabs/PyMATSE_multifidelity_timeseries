import numpy as np
from typing import Optional,Any,List,Callable
def odeint_rk45(f: Callable,
                y0: np.ndarray,
                timesteps: np.ndarray,
                dt: Optional[float] = None,
                tol: float = 1e-6,
                args: Optional[tuple] = ()):
    """
    Integrates a system of ordinary differential equations using the 
    Runge-Kutta-Fehlberg (RK45) method with adaptive step size control. The method
    explicitly calculates the solution at specified time points in `timesteps`.

    Parameters:
    -----------
    f : callable
        The derivative function of the system, f(y, t, *args). It must return an 
        array of the same shape as y0.
    y0 : np.ndarray
        Initial condition array.
    timesteps : np.ndarray
        Array of timesteps at which the solution is explicitly calculated.
    dt : float, optional
        Initial step size. If None, it is set to 1E-4 times the span of timesteps.
    tol : float, optional
        Tolerance for adaptive step size control.
    args : tuple, optional
        Extra arguments to pass to the derivative function.

    Returns:
    --------
    yf : np.ndarray
        Array containing the solution values at the specified timesteps.
    """
    t_span = [timesteps[0],timesteps[-1]]
    assert y0.ndim == 1, 'Please pass y0 as array, floats not implemented'
    try:
        f0 = f(y0, t_span[0],*args)
    except:
        print('Invalid method for derivative')
    assert type(f0) == np.ndarray, 'Time-derivative must return array!'
    assert len(f0) == len(y0), 'Time-derivative must have the same length as y0'
    
    if dt is None:
        dt = (timesteps[-1] - timesteps[0]) / 100.0

    yf = np.zeros((len(timesteps), len(y0)))
    yf[0, :] = y0

    t = timesteps[0]
    y = y0
    i = 1  # Index to keep track of the next timestep to store

    while i < len(timesteps):
        if t + dt > timesteps[i]:
            dt = timesteps[i] - t  # Adjust dt to hit the next timestep exactly

        # Compute RK45 stages
        k1 = f(y, t, *args)
        k2 = f(y + dt * (1/4) * k1, t + dt/4, *args)
        k3 = f(y + dt * (3/32) * k1 + dt * (9/32) * k2, t + dt*3/8, *args)
        k4 = f(y + dt * (1932/2197) * k1 - dt * (7200/2197) * k2 + dt * (7296/2197) * k3, t + dt*12/13, *args)
        k5 = f(y + dt * (439/216) * k1 - 8 * dt * k2 + dt * (3680/513) * k3 - dt * (845/4104) * k4, t + dt, *args)
        k6 = f(y - dt * (8/27) * k1 + 2 * dt * k2 - dt * (3544/2565) * k3 + dt * (1859/4104) * k4 - dt * (11/40) * k5, t + dt/2, *args)

        # Compute the 4th and 5th order estimates
        y4 = y + dt * (25/216 * k1 + 1408/2565 * k3 + 2197/4104 * k4 - 1/5 * k5)
        y5 = y + dt * (16/135 * k1 + 6656/12825 * k3 + 28561/56430 * k4 - 9/50 * k5 + 2/55 * k6)

        # Compute the error
        error = np.linalg.norm(y5 - y4) / np.linalg.norm(y5)
        # Adjust the step size based on the error
        if error < tol:
            # Accept the step
            t += dt
            y = y5
            if t == timesteps[i]:  # Check if we've reached the next desired timestep
                yf[i, :] = y
                i += 1  # Move to the next timestep
            dt = min((timesteps[-1] - t) / 100.0, dt * min(5.0, 0.84 * (tol / error) ** 0.25))  # Increase the step size but do not exceed the remaining time
        else:
            dt = dt * max(0.1, 0.84 * (tol / error) ** 0.25)  # Decrease the step size

    return yf

def odeint_rk4(f: Callable,
                y0: np.ndarray,
                timesteps: np.ndarray,                
                dt: Optional[float] = None,                
                args: Optional[tuple]=()):
    """
    Integrates a system of ordinary differential equations using the 
    Runge-Kutta (RK4) method.

    Parameters:
    -----------
    f : callable
        The derivative function of the system, f(y, t). It must return an 
        array of the same shape as y0.
    y0 : np.ndarray
        Initial condition array.
    timesteps : np.ndarray, optional
        Array of timesteps at which the solution is stored. If None, 101 
        linearly spaced points between t0 and tf are used.
    dt : float, optional
        Initial step size. If None, it is set to 1E-4 times the span of t_span.
    args : tuple, optional
        Extra arguments to derivative

    Returns:
    --------
    yf : np.ndarray
        Array containing the solution values at the specified timesteps.
    
    Notes:
    ------
    This is an minimal implementation 
    """
    t_span = [timesteps[0],timesteps[-1]]
    
    assert y0.ndim == 1, 'Please pass y0 as array, floats not implemented'
    try:
        f0 = f(y0, t_span[0],*args)
    except:
        print('Invalid method for derivative')
    assert type(f0) == np.ndarray, 'Time-derivative must return array!'
    assert len(f0) == len(y0), 'Time-derivative must have the same length as y0'
    
    if dt is None:
        dt = (t_span[1] - t_span[0])/50/len(timesteps)
    
    t = t_span[0]
    sol = []
    sol.append(y0)
    yf = np.zeros((len(timesteps),len(y0)))
    yf[0,:] = y0
    while t <= t_span[1]:
        add_to_returned_array = False
        dttemp = dt
        if np.min(np.abs(t + dt - timesteps)) < dt:
            add_t = np.argmin(np.abs(t + dt - timesteps))
            if t+dt>timesteps[add_t]:
                dttemp = t + dt - timesteps[add_t]
                add_to_returned_array = True
        
        k_1 = dttemp*f(sol[-1],t,*args)
        k_2 = dttemp*f(sol[-1]+dttemp/2*k_1,t+dt/2,*args)
        k_3 = dttemp*f(sol[-1]+dttemp/2*k_2,t+dt/2,*args)
        k_4 = dttemp*f(sol[-1]+dttemp*k_3,dt,*args)
        
        sol_update=sol[-1]+ 1/6*(k_1+2*k_2+2*k_3+k_4)
        sol.append(sol_update)
        t = t+dttemp
        
        if add_to_returned_array:
            yf[add_t,:] = sol_update.squeeze()
    
    return yf