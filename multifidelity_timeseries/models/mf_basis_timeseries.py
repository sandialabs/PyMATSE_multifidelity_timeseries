import numpy as np
from typing import List, Optional, Any, Tuple
import tensorflow as tf
import tensorflow_probability as tfp

import numpy as np
import gpflow
from typing import List, Optional, Any, Tuple
import tensorflow as tf
import tensorflow_probability as tfp
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Process
from joblib import Parallel,delayed
from itertools import repeat
import sys
import matplotlib.pyplot as plt
from matplotlib import rc

from multifidelity_timeseries.utils.special_interp import *

from multifidelity_timeseries.utils.gpflow_multifidelity_base import GPFlowMultiFidelityRegression
from multifidelity_timeseries.utils.plot_coeff_parity import *
class MultiFidelityBasisTimeSeries:
    """
    A class for multi-fidelity time series modeling using Gaussian Processes,
    with basis functions being used to represent time-series
    """

    def __init__(self,
                 inputs: List[np.ndarray],
                 targets: List[np.ndarray],
                 scale: Optional[Any] = None,
                 order: Optional[int] = 2,
                 mean_function: Optional[str] = 'constant',
                 interp: Optional[str] = 'fourier',
                 timescale: Optional[float] = 1.0,
                 degree: Optional[int] = 5,
                 kerneltype: Optional[str] = 'ARD-SE') -> None:
        """
        Initialize the GPFlowMultiFidelityTimeSeries class with the provided parameters.

        Args:
            inputs (List[np.ndarray]): List of input arrays for each fidelity level.
            targets (List[np.ndarray]): List of target arrays for each fidelity level.
            scale (Optional[Any], optional): Scale for input normalization. Defaults to None.
            order (Optional[int], optional): Order of the differential operator. Defaults to 2.
            mean_function (Optional[str], optional): Mean function for the Gaussian Process. Defaults to 'constant'.
            interp (Optional[str], optional): Interpolation method ('fourier' or 'legendre'). Defaults to 'fourier'.
            timescale (Optional[float], optional): Timescale for the timesteps. Defaults to 1.0.
            degree (Optional[int], optional): Degree of the interpolation function. Defaults to 5.
            kerneltype (Optional[str], optional): Type of kernel to be used in Gaussian Process. Defaults to 'ARD-SE'.

        Raises:
            AssertionError: If the number of inputs and targets are not equal.
            AssertionError: If the order is not 2 or 4.
            AssertionError: If the number of input features do not match across fidelities.
            AssertionError: If the number of output features do not match across fidelities.
            AssertionError: If the interpolation method is not 'fourier' or 'legendre'.
        """
        
        assert len(inputs) == len(targets), 'Same number of inputs and outputs needed!'
        self.dim = inputs[0].shape[1]
        self.dimt = targets[0].shape[1]
        self.L = len(inputs)
        
        assert order in [2, 4], 'Only 2nd and 4th order implemented!'
        self.order = order
        
        for l in range(1, self.L):
            assert inputs[l].shape[1] == self.dim, f'Wrong number of input features for fidelity - {l+1}'
            assert targets[l].shape[1] == self.dimt, f'Wrong number of outputs for fidelity - {l+1}'
        
        if scale is None:
            self.mins, self.maxs = np.min(inputs[0], axis=0), np.max(inputs[0], axis=0)
        else:
            assert scale.ndim == 2 and scale.shape[1] == 2
            self.mins, self.maxs = scale[:, 0], scale[:, 1]
        
        self.inputs = []
        for l in range(self.L):
            self.inputs.append((inputs[l] - self.mins) / (self.maxs - self.mins))
        
        assert interp in ['fourier', 'legendre'], 'Only Fourier and Legendre interpolation implemented'
        
        self.fn_interp = trig_interp if interp == 'fourier' else legendre_interp
        self.fn_predict = trig_predict if interp == 'fourier' else legendre_predict
        
        self.timesteps = timescale * np.arange(targets[0].shape[1])
        
        self.targets = targets
        self.degree = degree
        
        self._transform_targets()
        self._scale_coefficients()
        self._initialize(kerneltype=kerneltype)
    
    def _transform_targets(self) -> None:
        """
        Transform the target time series to their coefficient representation using the interpolation function.
        """
        self.targets_coeff = []
        for l in range(self.L):
            self.targets_coeff.append(np.vstack([self.fn_interp(self.timesteps, self.targets[l][i, :], self.degree)[1] \
                                                 for i in range(self.inputs[l].shape[0])]))
        self.dimcoeff = self.targets_coeff[0].shape[1]
    
    def _scale_coefficients(self) -> None:
        """
        Scale the coefficients of the transformed targets to the range [0, 1].
        """
        self.mins_t, self.maxs_t = np.zeros((self.L, self.dimcoeff)), np.zeros((self.L, self.dimcoeff))
        for l in range(self.L):
            self.mins_t[l, :], self.maxs_t[l, :] = np.min(self.targets_coeff[l], axis=0), np.max(self.targets_coeff[l], axis=0)
            self.targets_coeff[l] = (self.targets_coeff[l] - self.mins_t[l, :]) / (self.maxs_t[l, :] - self.mins_t[l, :])
    
    def _initialize(self, kerneltype) -> None:
        """
        Initialize Gaussian Process models for each coefficient dimension.
        
        Args:
            kerneltype (str): Type of kernel to be used in Gaussian Process.
        """
        self.gpscoeff = []
        
        for d in range(self.dimcoeff):
            inputs = [self.inputs[l] for l in range(self.L)]
            targets = [self.targets_coeff[l][:, d].reshape(-1, 1) for l in range(self.L)]
            
            gpcoeff = GPFlowMultiFidelityRegression(inputs, targets, kerneltype=kerneltype, order=self.order)
            self.gpscoeff.append(gpcoeff)
    
    def optimize(self, num_processes=None,n_restarts=30) -> None:
        """
        Optimize the Gaussian Process models for each coefficient dimension.
        
        Args:
            num_processes (int, optional): Number of processes to use for parallel optimization. Defaults to 16.
        """
        num_processes = self.dimcoeff or num_processes
        
        for d in range(self.dimcoeff):
            self.gpscoeff[d].optimize(n_restarts = n_restarts)
        
        # _ = Parallel(n_jobs=-2)(
        #     delayed(gpcoeff.optimize)() for gpcoeff in self.gpscoeff
        # )
    def predict_representation(self,
                              x: np.ndarray,
                              plot_parity=False,
                              ground_truth: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict the coefficient representation for given inputs.

        Args:
            x (np.ndarray): Input data.
            plot_parity (bool, optional): Whether to plot parity plots. Defaults to False.
            ground_truth (Optional[np.ndarray], optional): Ground truth data for parity plots. Defaults to None.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted coefficient means and variances.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        else:
            assert x.shape[1] == self.dim
        
        x = (x - self.mins) / (self.maxs - self.mins)
        
        coeffmean, coeffvar = np.zeros((x.shape[0], self.L, self.dimcoeff)),\
                             np.zeros((x.shape[0], self.L, self.dimcoeff))
        
        for d in range(self.dimcoeff):
            muvarcoeffpredtemp = self.gpscoeff[d].predict(x)
            coeffmean[..., d], coeffvar[..., d] = np.array(muvarcoeffpredtemp[0]).T,\
                                                  np.array(muvarcoeffpredtemp[1]).T
        
        coeffmean = coeffmean * (self.maxs_t - self.mins_t) + self.mins_t
        coeffvar = coeffvar * (self.maxs_t - self.mins_t)**2
        
        if plot_parity:
            if ground_truth is None:
                raise ValueError('Supply ground-truth for parity plots!')
            if ground_truth.shape != coeffmean.shape:
                raise ValueError('Different sized matrices!')
            plot_basiscoeff_parity(ground_truth, coeffmean, coeffvar)
        return coeffmean, coeffvar
    
    def predict(self, 
                x:np.ndarray,
                highest:Optional[bool] = False,
                num_processes:Optional[int] = None) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]]]:
        """
        Predict the mean and variance of the time series at new input locations.
        
        Args:
            x (np.ndarray): New input locations.
            highest (bool, optional): If True, return only the highest fidelity prediction. Defaults to False.
        
        Returns:
            Tuple[List[List[np.ndarray]], List[List[np.ndarray]]]: Predicted mean and variance of the time series at new input locations.
        """
        mu, var = [], []
        
        num_processes = self.dimcoeff or num_processes
        mucoeff,varcoeff = self.predict_representation(x)
        
        for l in range(self.L):
            mu.append(np.vstack([self.fn_predict(mucoeff[i, l, :], 
                                                 self.timesteps) \
                                                     for i in range(x.shape[0])]))
            var.append(np.vstack([self.fn_predict(varcoeff[i, l, :], 
                                                  self.timesteps,variance=True) \
                                                      for i in range(x.shape[0])]))
        
        if highest:
            return mu[-1], var[-1]
        
        return mu, var