import numpy as np
from typing import Optional,Any,List,Callable
from itertools import combinations_with_replacement
from pysindy import PolynomialLibrary,FiniteDifference,STLSQ,SINDy
from scipy.linalg import expm,sqrtm
from scipy.integrate import odeint
import jax.numpy as jnp
from jax import jit,jacobian,vmap



def sindycustom(X: np.ndarray, 
          timesteps: np.ndarray, 
          dt: Optional[float] = None, 
          order: Optional[int] = 2, 
          tol: Optional[float] = 1e-6, 
          threshold: Optional[float] = 0.01, 
          alpha: Optional[float] = 0.01, 
          max_iter: Optional[int] = 20, 
          predict: Optional[bool] = False, 
          coeffs: Optional[np.ndarray] = None,
          return_std: Optional[bool] = False,
          Xcov: Optional[np.ndarray] = None,
          coeffcov: Optional[np.ndarray] = None,
          featuretype: Optional[str] = 'poly'):
    """
    Sparse Identification of Nonlinear Dynamics (SINDy) implementation with an option to either calibrate and return coefficients or predict the integrated solution based on supplied coefficients.

    Parameters:
    -----------
    X : np.ndarray
        Input data matrix of shape (n_features, n_timesteps) or 1-D array.
    timesteps : np.ndarray
        Array of timesteps corresponding to the data.
    dt : float, optional
        Timestep size for integration. If None, it's inferred from timesteps.
    order : int, optional
        Order of polynomial features.
    tol : float, optional
        Tolerance for adaptive step size control.
    threshold : float, optional. Defaults to 0.01
        Threshold for Regression.
    alpha : float, optional
        Regularization parameter for Regression.
    max_iter : int, optional
        Maximum iterations for STLSQ.
    predict : bool, optional
        If True, predicts the integrated solution based on supplied coeffs. Otherwise, calibrates and returns coefficients.
    coeffs : np.ndarray, optional
        Coefficients for prediction. Required if predict=True.

    Returns:
    --------
    If predict=False, returns calibrated coefficients. If predict=True, returns the integrated solution based on supplied coeffs.
    """

    def finite_difference(arr, dt):
        """Calculate finite difference time derivative using 4th order centered finite difference."""
        darr = np.zeros_like(arr)
        
        # Use 4th order centered finite difference for interior points
        darr[:, 2:-2] = (-arr[:, 4:] + 8 * arr[:, 3:-1] - 8 * arr[:, 1:-3] + arr[:, :-4]) / (12 * dt)
        
        # Use lower order finite differences for the boundaries
        darr[:, 0] = (arr[:, 1] - arr[:, 0]) / dt
        darr[:, 1] = (arr[:, 2] - arr[:, 0]) / (2 * dt)
        darr[:, -2] = (arr[:, -1] - arr[:, -3]) / (2 * dt)
        darr[:, -1] = (arr[:, -1] - arr[:, -2]) / dt
        
        return darr
    
    def generate_poly_features(x,order=order):
        x = jnp.asarray(x)
        n_features = len(x)
        combinations = [combinations_with_replacement(range(n_features), i) for i in range(order + 1)]
        flat_combinations = [item for sublist in combinations for item in sublist]
        poly_features = jnp.ones(len(flat_combinations))
        for i, comb in enumerate(flat_combinations):
            lcomb = jnp.asarray(comb,dtype=jnp.int16)
            poly_features = poly_features.at[i].set(jnp.prod(x[lcomb]))
        return poly_features
    
    def generate_polyexp_features(x,order=order):
        x = jnp.asarray(x)
        n_features = len(x)
        combinations = [combinations_with_replacement(range(n_features), i) for i in range(order + 1)]
        flat_combinations = [item for sublist in combinations for item in sublist]
        poly_features = jnp.ones(len(flat_combinations))
        for i, comb in enumerate(flat_combinations):
            lcomb = jnp.asarray(comb,dtype=jnp.int16)
            poly_features = poly_features.at[i].set(jnp.prod(x[lcomb]))
        return jnp.exp(poly_features)
        
    
    if featuretype == 'poly':
        generate_features =generate_poly_features
    elif featuretype == 'polyexp':
        generate_features = generate_polyexp_features
    else:
        raise ValueError('Only polynomial and exponential polynomial allowed')
    
    

    def stlsq(X, y, threshold, alpha, max_iter):
        """Sequentially Thresholded Least Squares."""
        X_aug = np.vstack([X, np.sqrt(alpha) * np.eye(X.shape[1])])
        y_aug = np.vstack([y, np.zeros((X.shape[1],1))])
        coef = np.linalg.lstsq(X_aug, y_aug, rcond=None)[0].squeeze()
        for _ in range(max_iter):
            small_coef = np.abs(coef) < threshold
            if sum(small_coef) == X.shape[1]: return np.zeros(X.shape[1])
            coef[small_coef] = 0
            non_zero_indices = np.logical_not(small_coef)
            if np.any(non_zero_indices):
                where_non_zero = np.argwhere(non_zero_indices).squeeze()
                X_aug_temp = X_aug[:, where_non_zero]
                if X_aug_temp.ndim == 1: X_aug_temp = X_aug_temp.reshape(-1,1)
                coef[where_non_zero] = np.linalg.lstsq(X_aug_temp, y_aug, rcond=None)[0].squeeze()
        return coef
    
    def linearizer(m1,m2,dt):
        m1_squared = m1 @ m1
        m1m2 = m1 @ m2
        
        t1 = m1*dt + m1_squared*dt**2/2
        t2 = m2*dt + m1m2*dt**2/2
            
        return jnp.hstack([t1,t2])
        
    jit_gen_features = jit(generate_features)
    jit_gen_features_jac = jit(jacobian(jit_gen_features))
    jit_linearizer = jit(linearizer)
    
    if dt is None:
        dt = np.mean(np.diff(timesteps))

    if X.ndim == 1:
        Xrow = X.copy().reshape(1,-1) #(1, n_timesteps)
        Xcol = X.copy().reshape(-1,1) #( n_timesteps, 1)
    else:
        Xrow = X.copy() # (n_features, n_timesteps)
        Xcol = Xrow.copy().T # (n_timesteps, n_features )

    if not predict:
        # Calibrate and return coefficients
        dX_dt = finite_difference(Xrow, dt) # dX_dt = (n_features, n_timesteps )
        X_poly = vmap(jit_gen_features)(Xcol) # X_poly = (n_timesteps, n_poly_features )
        X_poly = np.array(X_poly) # converting from jax array to numpy
        coeffs = stlsq(X_poly, dX_dt.T, threshold, alpha, max_iter)
        return coeffs
    else:
        
        
        if hasattr(X,"__len__"):
            lX = len(X)
        else:
            lX = 1
        
        # Predict using supplied coefficients
        if coeffs is None:
            raise ValueError("Coefficients must be supplied for prediction.")
        if coeffs.ndim == 1:
            coeffs = coeffs.reshape(-1,1)
        
        # No checks are implemented - use carefully!
        def model(y, t,coeffs):
            return np.array(generate_features(np.atleast_1d(y), order)) @ coeffs
        
        # Use odeint_rk45 for prediction
        predicted = odeint(model,X,t=timesteps,args=(coeffs,)) 
        # predicted = odeint_rk4(model,X,timesteps=timesteps,args=(coeffs,))
        if not return_std:
            return predicted
        else:
            if Xcov is None or coeffcov is None:
                raise ValueError('Initial covariance for solution variable \
                    and Covariance of the \
                    coefficients is needed for uncertainty propagation')
            # Calculate Jacobians for linearization 
            dxdot_dx = np.array(vmap(jit_gen_features_jac)(predicted))
            if dxdot_dx.ndim == 2:
                dxdot_dx = dxdot_dx[...,np.newaxis]
            dxdot_dx = np.swapaxes(dxdot_dx,1,2)
            dxdot_dx = dxdot_dx @ coeffs
            
            dxdot_dcoeff = np.array(vmap(jit_gen_features)(predicted))
            if dxdot_dcoeff.ndim == 2:
                dxdot_dcoeff = dxdot_dcoeff[...,np.newaxis]
            dxdot_dcoeff = np.swapaxes(dxdot_dcoeff,1,2)
            
            dtimes = np.diff(timesteps)
            dxdot_dcoeff,dxdot_dx = dxdot_dcoeff[1:,...],dxdot_dx[1:,...]
            
            # jit for matrix exponentials is not strictly speaking necessary,
            # but we're using it anyways to make it faster
            exp_mats = vmap(jit_linearizer)(dxdot_dx,dxdot_dcoeff,dtimes)
            
            t1,t2 = exp_mats[...,:lX], exp_mats[...,lX:]
            
            Xcov = np.atleast_2d(Xcov)
            Xcovs = np.zeros((len(timesteps),*Xcov.shape))
            Xcovs[0,...] = Xcov
            for i in range(1,len(timesteps)):
                Xcovs[i,...] = Xcovs[i-1,...]+2*t1[i,...] @ Xcovs[i-1,...] +\
                     t1[i,...] @ Xcovs[i-1,...] @ t1[i,...].T + \
                         t2[i,...] @ coeffcov @ t2[i,...].T
            
            return predicted,Xcovs


def sindydefault(timesteps: np.ndarray, 
          X: np.ndarray, 
          order: Optional[int] = 2, 
          tol: Optional[float] = 1e-6, 
          threshold: Optional[float] = 0.01, 
          alpha: Optional[float] = 0.1, 
          max_iter: Optional[int] = 200, 
          predict: Optional[bool] = False, 
          coeffs: Optional[np.ndarray] = None,
          return_std: Optional[bool] = False,
          Xcov: Optional[np.ndarray] = None,
          coeffcov: Optional[np.ndarray] = None):
    """
    Sparse Identification of Nonlinear Dynamics (SINDy) implementation with an option to either calibrate and return coefficients or predict the integrated solution based on supplied coefficients.

    Parameters:
    -----------
    timesteps : np.ndarray
        Array of timesteps corresponding to the data.
    X : np.ndarray
        Input data matrix. 
        If predict = False, shape = (n_features,n_timesteps)
        Otherwise, treated as initial value (X0) with shape = (n_features)
    order : int, optional
        Order of finite difference.
    poly_order: int, optimal
        Order of polynomial features
    tol : float, optional
        Tolerance for adaptive step size control.
    threshold : float, optional
        Threshold for STLSQ.
    alpha : float, optional
        Regularization parameter for STLSQ.
    max_iter : int, optional
        Maximum iterations for STLSQ.
    predict : bool, optional
        If True, predicts the integrated solution based on supplied coeffs. Otherwise, calibrates and returns coefficients.
    coeffs : np.ndarray, optional
        Coefficients for prediction. Required if predict=True.

    Returns:
    --------
    If predict=False, returns calibrated coefficients. If predict=True, returns the integrated solution based on supplied coeffs.
    """
    
    differentiation_method = FiniteDifference(order=2)
    feature_library = PolynomialLibrary(degree=order)
    optimizer = STLSQ(threshold=threshold,alpha=alpha,max_iter=max_iter)
    model = SINDy(differentiation_method=differentiation_method,
                  feature_library=feature_library,
                  optimizer=optimizer)
    
    if not predict:
        model.fit(X,timesteps)
        return model.coefficients()
    else:
        # Predict using supplied coefficients
        if coeffs is None:
            raise ValueError("Coefficients must be supplied for prediction.")
        
        if not return_std:
        
            # No checks are implemented - use carefully!
            def Xdot(x, t,coeffs):
                return np.array([coeffs @ feature_library.transform(x)])
            
            # Use odeint_rk4 for prediction
            predicted = odeint(Xdot,X,t=timesteps,args=(coeffs,)) 
            return predicted
        
        else: 
            
            raise NotImplementedError('TBD: Check in soon!')

