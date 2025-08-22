import numpy as np
import gpflow
from gpflow.kernels import SquaredExponential,Matern52,Matern32
from gpflow import optimizers
from gpflow.utilities import deepcopy
from gpflow.functions import Linear, Polynomial, Constant
from typing import List, Optional, Any, Tuple
import tensorflow as tf
import tensorflow_probability as tfp
from gpflow import set_trainable

from joblib import Parallel,delayed
from gpflow.models import GPR
import sys
from multifidelity_timeseries.utils.special_interp import *
from multifidelity_timeseries.utils.plot_coeff_parity import *
from multifidelity_timeseries.utils.smoothing import smoothed
class BasisTimeSeries:
    """
    A class for modeling time series data using Gaussian Process regression with GPFlow.

    Attributes:
        inputs (np.ndarray): Input data.
        targets (np.ndarray): Target data.
        scale (Optional[Any]): Scaling information for inputs. Defaults to None.
        oscale (Optional[Any]): Scaling information for outputs. Defaults to None.
        mean_function (str): Type of mean function. Defaults to 'constant'.
        interp (str): Interpolation method, either 'fourier' or 'legendre'. Defaults to 'fourier'.
        timescale (float): Scaling factor for time. Defaults to 1.0.
        degree (int): Degree of interpolation. Defaults to 5.
        kerneltype (str): Type of kernel function. Defaults to 'ARD-SE'.
        meantype (str): Type of mean function. Defaults to 'none'.

    Methods:
        optimize(self, n_restarts=50):
            Optimizes the Gaussian process regression models.

        predict(self, x: np.ndarray, timescale: Optional[float] = 1.0) -> Tuple[np.ndarray, np.ndarray]:
            Predicts target values for given inputs.

        predict_representation(self, x: np.ndarray, plot_parity=False, coeff: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
            Predicts the representation coefficients for given inputs.
    """
    
    def __init__(self,
                 inputs: np.ndarray,
                 targets: np.ndarray,
                 scale: Optional[Any] = None,
                 oscale: Optional[Any] = None,
                 mean_function: str = 'constant',
                 interp: Optional[str] = 'fourier',
                 timescale: Optional[float] = 1.0,
                 degree: Optional[int] = 5,
                 kerneltype: Optional[str] = 'ARD-SE',
                 meantype: Optional[str] = 'none') -> None:
        """
        Initializes the BasisTimeSeries instance.

        Args:
            inputs (np.ndarray): Input data.
            targets (np.ndarray): Target data.
            scale (Optional[Any]): Scaling information for inputs. Defaults to None.
            oscale (Optional[Any]): Scaling information for outputs. Defaults to None.
            mean_function (str): Type of mean function. Defaults to 'constant'.
            interp (Optional[str]): Interpolation method, either 'fourier' or 'legendre'. Defaults to 'fourier'.
            timescale (Optional[float]): Scaling factor for time. Defaults to 1.0.
            degree (Optional[int]): Degree of interpolation. Defaults to 5.
            kerneltype (Optional[str]): Type of kernel function. Defaults to 'ARD-SE'.
            meantype (Optional[str]): Type of mean function. Defaults to 'none'.

        Raises:
            AssertionError: If the number of inputs and targets are not equal.
        """
        assert inputs.shape[0] == targets.shape[0], 'Unequal number of inputs and targets!'
        
        self.dim = inputs.shape[1]
        self.N = inputs.shape[0]
        
        if oscale is None:
            oscale = np.array([np.min(targets), np.max(targets)])
        else:
            assert len(oscale) == 2, 'Output scale incorrect, supply 2 values'
        
        if scale is None:
            self.mins, self.maxs = np.min(inputs, axis=0), np.max(inputs, axis=0)
        else:
            assert scale.shape == (inputs.shape[1], 2)
            self.mins, self.maxs = scale[:, 0], scale[:, 1]
        
        self.inputs = (inputs - self.mins) / (self.maxs - self.mins)
        
        assert interp in ['fourier', 'legendre'], 'Only Fourier and Legendre interpolation implemented'
        
        self.interp = interp
        self.timesteps = timescale * np.arange(targets.shape[1])
        self.min_o,self.max_o = np.min(targets),np.max(targets)
        self.targets = (targets.copy()-self.min_o)/(self.max_o-self.min_o)
        self.degree = degree
        
        if kerneltype == 'ARD-SE':
            self.kernel_fn = SquaredExponential
        elif kerneltype == 'Matern52':
            self.kernel_fn = Matern52
        elif kerneltype == 'Matern32':
            self.kernel_fn = Matern32
        else:
            raise NotImplementedError
        
        assert meantype in ['none', 'constant', 'linear']
        self.meantype = meantype
        
        self._transform_targets()
        self._scale_coefficients()
        self._initialize()
    
    def _transform_targets(self) -> None:
        """
        Transforms the target data using the specified interpolation method.
        """
        fn_interp = trig_interp if self.interp == 'fourier' else legendre_interp
        res = Parallel(n_jobs=-2)(delayed(fn_interp)(self.timesteps, self.targets[i, :], self.degree) for i in range(self.N))
        
        self.targets_coeff = np.vstack([res[i][1] for i in range(self.N)])
        self.dimcoeff = self.targets_coeff.shape[1]
        print(self.targets_coeff.shape)
    
    def _scale_coefficients(self) -> None:
        """
        Scales the coefficients of the transformed target data.
        """
        self.mins_t, self.maxs_t = np.min(self.targets_coeff, 0), np.max(self.targets_coeff, 0)
        self.targets_coeff = (self.targets_coeff - self.mins_t) / (self.maxs_t - self.mins_t)
    
    def _initialize(self) -> None:
        """
        Initializes the Gaussian process regression models.
        """
        self.models = []
        for d in range(self.dimcoeff):
            kernel = self.kernel_fn(lengthscales=list(0.5 * np.ones(self.dim)))
            model = GPR((self.inputs, self.targets_coeff[:, d].reshape(-1, 1)), kernel=kernel)
            self.models.append(model)
    
    def _reinitialize(self, d: int, nugget: Optional[float] = 1E-05) -> None:
        """
        Re-initializes the Gaussian process regression models for restarts.

        Args:
            d (int): Index of the model.
        """
        lengthscales = np.repeat(0.5, self.dim) + 10 * np.random.rand(self.dim)
        
        if self.meantype == 'none':
            mean_fn = None
        elif self.meantype == 'constant':
            mean_fn = Constant()
        elif self.meantype == 'linear':
            mean_fn = Polynomial(1, self.inputs.shape[1], 1)
        
        assert d < self.dimcoeff
        kernel = self.kernel_fn(lengthscales=lengthscales)
        model = GPR((self.inputs, self.targets_coeff[:, d].reshape(-1, 1)), 
                    kernel=kernel, noise_variance=nugget, mean_function=mean_fn)
        set_trainable(model.likelihood, False)
        
        self.models[d] = deepcopy(model)
    
    def optimize(self, n_restarts: int = 50, nugget: Optional[float] = 1E-05) -> None:
        """
        Optimizes the Gaussian process regression models.

        Args:
            n_restarts (int): Number of restarts for optimization. Defaults to 50.
        """
        for d in range(self.dimcoeff):
            fun0 = np.inf
            for _ in range(n_restarts):
                self._reinitialize(d,nugget=nugget)
                
                opt = optimizers.Scipy()
                
                try:
                    res = opt.minimize(self.models[d].training_loss, self.models[d].trainable_variables, options=dict(maxiter=5000))
                    if res.fun < fun0:
                        fun0 = res.fun
                        tempmodel = deepcopy(self.models[d])
                    else:
                        self.models[d] = deepcopy(tempmodel)
                except:
                    pass
                
            print('Objective for Coefficient %d: %g' % (d + 1, fun0), flush=True)
    
    def predict_representation(self, x: np.ndarray, plot_parity: bool = False, coeff: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predicts the representation coefficients for given inputs.

        Args:
            x (np.ndarray): Input data.
            plot_parity (bool): Whether to plot parity plots. Defaults to False.
            coeff (Optional[np.ndarray]): Ground-truth coefficients for parity plots. Required if plot_parity is True.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted coefficients and their variances.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        else:
            assert x.shape[1] == self.dim
        
        x = (x - self.mins) / (self.maxs - self.mins)
        
        coeffmean, coeffvar = np.zeros((x.shape[0], self.dimcoeff)), np.zeros((x.shape[0], self.dimcoeff))

        for d in range(self.dimcoeff):
            coeffmean[:, d] = (self.models[d].predict_y(x)[0].numpy().flatten()) * (self.maxs_t[d] - self.mins_t[d]) + self.mins_t[d]
            coeffvar[:, d] = self.models[d].predict_y(x)[1].numpy().flatten() * (self.maxs_t[d] - self.mins_t[d]) ** 2
        
        if plot_parity:
            assert coeff is not None, 'Supply ground-truth for parity plots!'
            plot_basiscoeff_parity(coeff, coeffmean, coeffvar)
        
        return coeffmean, coeffvar
    
    def predict(self, x: np.ndarray, 
                timescale: Optional[float] = 1.0,
                smoothing = False,
                alpha=0.2,
                beta=0.2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predicts target values for given inputs.

        Args:
            x (np.ndarray): Input data.
            timescale (Optional[float]): Scaling factor for time. Defaults to 1.0.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted targets and their variances.
        """
        coeffmean, coeffvar = self.predict_representation(x)
        
        fn_predict = trig_predict if self.interp == 'fourier' else legendre_predict
        timesteps = timescale * self.timesteps
        
        targets = np.vstack([fn_predict(coeffmean[i, :], timesteps) for i in range(x.shape[0])])
        variances = np.vstack([fn_predict(coeffvar[i, :], timesteps, variance=True) for i in range(x.shape[0])])
        
        if smoothing:
            targets,variances = smoothed(targets,variances,alpha=alpha,beta=beta)
        
        
        return targets*(self.max_o - self.min_o)+self.min_o,variances*(self.max_o - self.min_o)**2
    
