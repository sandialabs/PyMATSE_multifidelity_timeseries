import numpy as np
from typing import List, Optional, Any, Tuple

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Process
from joblib import Parallel,delayed

from multifidelity_timeseries.utils.helper_functions import sindycustom
from multifidelity_timeseries.utils.gpflow_multifidelity_base import GPFlowMultiFidelityRegression
from multifidelity_timeseries.utils.plot_coeff_parity import *

class MultiFidelitySINDyTimeSeries:
    '''
    A class for Multi-Fidelity Gaussian Process emulation of time-series,
    using Sparse Identification of Nonlinear Dynamics (SINDy)
    '''
    def __init__(self,
                 inputs: List[np.ndarray],
                 targets: List[np.ndarray],
                 scale: Optional[Any] = None,
                 order: Optional[int] = 2,
                 meantype: Optional[str] = 'constant',
                 timescale: Optional[float] = 1.0,
                 degree: Optional[int] = 2,
                 kerneltype: Optional[str] = 'ARD-SE',
                 threshold: Optional[float] = 0.01,
                 max_iter: Optional[int] = 200,
                 alpha: Optional[float] = 0.1) -> None:
        """
        Initialize the MultiFidelitySINDyTimeSeries class with the provided parameters.

        Args:
            inputs (List[np.ndarray]): List of input arrays for each fidelity level.
            targets (List[np.ndarray]): List of target arrays for each fidelity level.
            scale (Optional[Any], optional): Scale for input normalization. Defaults to None.
            order (Optional[int], optional): Order of the differential operator. Defaults to 2.
            meantype (Optional[str], optional): Mean function for the Gaussian Process. Defaults to 'constant'.
            timescale (Optional[float], optional): Timescale for the timesteps. Defaults to 1.0.
            degree (Optional[int], optional): Degree of the interpolation function. Defaults to 2.
            kerneltype (Optional[str], optional): Type of kernel to be used in Gaussian Process. Defaults to 'ARD-SE'.
            threshold (Optional[float], optional): Threshold for SINDy. Defaults to 0.01.
            max_iter (Optional[int], optional): Maximum iterations for SINDy. Defaults to 200.
            alpha (Optional[float], optional): Regularization parameter for SINDy. Defaults to 0.1.

        Raises:
            AssertionError: If the number of inputs and targets are not equal.
            ValueError: If the order is not 2 or 4.
            AssertionError: If the number of input features do not match across fidelities.
            AssertionError: If the number of output features do not match across fidelities.
            ValueError: If the kernel type is not 'ARD-SE', 'Matern52', or 'Matern32'.
            ValueError: If the mean type is not 'none', 'constant', or 'linear'.
        """
        
        self._validate_inputs(inputs, targets, order)
        self._initialize_scaling(inputs, scale)
        self._normalize_inputs(inputs)
        self._normalize_targets(targets)
        
        self.timesteps = timescale * np.arange(targets[0].shape[1])
        self.degree = degree
        
        self._validate_kernel_and_mean(kerneltype, meantype)
        self.meantype = meantype
        self.kerneltype = kerneltype
        
        self._transform_targets(threshold, max_iter, alpha)
        self._scale_coefficients()

        self._initialize()
    
    def _validate_inputs(self, inputs, targets, order):
        """
        Validate the inputs and targets, and set class attributes.

        Args:
            inputs (List[np.ndarray]): List of input arrays for each fidelity level.
            targets (List[np.ndarray]): List of target arrays for each fidelity level.
            order (int): Order of the differential operator.
        """
        assert len(inputs) == len(targets), 'Same number of inputs and outputs needed!'
        self.dim = inputs[0].shape[1]
        self.dimt = targets[0].shape[1]
        self.L = len(inputs)
        
        if order not in [2, 4]:
            raise ValueError('Only 2nd and 4th order Taylor-series implemented!')
        self.order = order
        
        for l in range(1, self.L):
            assert inputs[l].shape[1] == self.dim, f'Wrong number of input features for fidelity - {l+1}'
            assert targets[l].shape[1] == self.dimt, f'Wrong number of outputs for fidelity - {l+1}'

    def _initialize_scaling(self, inputs, scale):
        """
        Initialize scaling factors for input normalization.

        Args:
            inputs (List[np.ndarray]): List of input arrays for each fidelity level.
            scale (Optional[Any]): Scale for input normalization.
        """
        if scale is None:
            self.mins, self.maxs = np.min(inputs[0], axis=0), np.max(inputs[0], axis=0)
        else:
            assert scale.ndim == 2 and scale.shape[1] == 2
            self.mins, self.maxs = scale[:, 0], scale[:, 1]
    
    def _normalize_inputs(self, inputs):
        """
        Normalize the input arrays.

        Args:
            inputs (List[np.ndarray]): List of input arrays for each fidelity level.
        """
        self.inputs = [(inputs[l] - self.mins) / (self.maxs - self.mins) for l in range(self.L)]
    
    def _normalize_targets(self, targets):
        """
        Normalize the target arrays.

        Args:
            targets (List[np.ndarray]): List of target arrays for each fidelity level.
        """
        self.min_o = np.array([np.min(targets[l].copy()) for l in range(self.L)])
        self.max_o = np.array([np.max(targets[l].copy()) for l in range(self.L)])
        
        self.targets0 = [targets[l][:, 0].copy() for l in range(self.L)]
        self.targets = [(targets[l] - self.min_o[l]) / (self.max_o[l] - self.min_o[l]) for l in range(self.L)]
    
    def _validate_kernel_and_mean(self, kerneltype, meantype):
        """
        Validate the kernel and mean types.

        Args:
            kerneltype (str): Type of kernel to be used in Gaussian Process.
            meantype (str): Mean function for the Gaussian Process.
        """
        if kerneltype not in ['ARD-SE', 'Matern52', 'Matern32']:
            raise ValueError('Only ARD-SE, Matern52 and Matern32 implemented')
        
        if meantype not in ['none', 'constant', 'linear']:
            raise ValueError('Only zero, constant and linear trends implemented')
    
    def _transform_targets(self,threshold,max_iter,alpha) -> None:
        """
        Transform the target time series to their coefficient representation using SINDy.

        Args:
            threshold (float): Threshold for SINDy.
            max_iter (int): Maximum iterations for SINDy.
            alpha (float): Regularization parameter for SINDy.
        """
        self.targets_coeff_initial = []
        self.pruned = np.zeros((self.L,self.degree + 2))
        for l in range(self.L):
            results = Parallel(n_jobs=-2)(delayed(sindycustom)(X=self.targets[l][i,:],
                                                  timesteps=self.timesteps,
                                                  order=self.degree,
                                                  max_iter=max_iter,
                                                  threshold=threshold,
                                                  alpha=alpha)\
                                      for i in range(self.targets[l].shape[0]))
            targets_coeff = np.vstack([res.squeeze() for res in results])
            targets_coeff_initial = np.hstack([self.targets0[l].copy().reshape(-1,1),\
                                                targets_coeff])
            self.pruned[l,:] = np.array([(targets_coeff_initial[:,d]==0).all() \
                                        for d in range(self.degree+2)])
            self.targets_coeff_initial.append(targets_coeff_initial.copy())
            
        self.dimcoeff = self.targets_coeff_initial[0].shape[1]
        self.pruned = self.pruned.astype(np.int16)
        print(self.pruned)
        
    def _scale_coefficients(self) -> None:
        """
        Scale the coefficients of the transformed targets to the range [0, 1].
        """
        self.mins_t, self.maxs_t = np.zeros((self.L, self.dimcoeff)), \
                                    np.zeros((self.L, self.dimcoeff))
        for l in range(self.L):
            self.mins_t[l, :], self.maxs_t[l, :] = np.min(self.targets_coeff_initial[l].copy(), 0),\
                                                    np.max(self.targets_coeff_initial[l].copy(), 0)
            
            
            # Contingencies for zero values:
            self.maxs_t[l,np.argwhere(self.pruned[l,:])] =1
            
            
        self.targets_coeff_initial[l] = (self.targets_coeff_initial[l].copy() - self.mins_t[l, :]) / \
                                        (self.maxs_t[l, :] - self.mins_t[l, :])
        print(self.mins_t)
        print(self.maxs_t)
                                            
    def _initialize(self) -> None:
        """
        Initialize Gaussian Process models for each coefficient dimension.
        
        Args:
            kerneltype (str): Type of kernel to be used in Gaussian Process.
        """
        self.gpscoeff = []
        
        for d in range(self.dimcoeff):
            inputs = [self.inputs[l] for l in range(self.L)]
            targets = [self.targets_coeff_initial[l][:, d].reshape(-1, 1) for l in range(self.L)]
            
            gpcoeff = GPFlowMultiFidelityRegression(inputs, targets, 
                                                    kerneltype=self.kerneltype, 
                                                    order=self.order,
                                                    meantype=self.meantype,
                                                    pruned=self.pruned[:,d])
            self.gpscoeff.append(gpcoeff)
    
    def optimize(self, num_processes=None, n_restarts=50) -> None:
        """
        Optimize the Gaussian Process models for each coefficient dimension.
        
        Args:
            num_processes (int, optional): Number of processes to use for parallel optimization. Defaults to None.
            n_restarts (int, optional): Number of restarts for optimization. Defaults to 30.
        """
        num_processes = self.dimcoeff or num_processes
        
        for d in range(self.dimcoeff):
            self.gpscoeff[d].optimize(n_restarts=n_restarts)
        
        # _ = Parallel(n_jobs=-2)(
        #     delayed(gpcoeff.optimize)(n_restarts=n_restarts) for gpcoeff in self.gpscoeff
        # )
    
    def predict_representation(self,
                              x: np.ndarray,
                              plot_parity=False,
                              ground_truth: Optional[np.ndarray] = None,
                              highest: Optional[bool] = False) -> Tuple[np.ndarray, np.ndarray]:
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
            plot_sindycoeff_parity(ground_truth, coeffmean[:,-1,:], coeffvar[:,-1,:])
        if highest: return coeffmean[:,-1,:],coeffvar[:,-1,:]
        return coeffmean, coeffvar
    
    def predict(self,
                x: np.ndarray,
                coeffmean: Optional[np.ndarray] = None,
                coeffvar: Optional[np.ndarray] = None,
                timescale: Optional[float] = 1.0,
                highest: Optional[bool] = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict target values for given inputs.

        Args:
            x (np.ndarray): Input data.
            coeffmean (Optional[np.ndarray], optional): Mean of the coefficients. Defaults to None.
            coeffvar (Optional[np.ndarray], optional): Variance of the coefficients. Defaults to None.
            timescale (Optional[float], optional): Scaling factor for time. Defaults to 1.0.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted targets and their variances.
        """
        if coeffmean is None or coeffvar is None:
            coeffmean, coeffvar = self.predict_representation(x)
        
        # This is unfortunately repeated, but we need to re-re-scale the initial value 
        # to (0,1) before using it as the initial condition 
        coeffmean[...,0], coeffvar[...,0] = (coeffmean[...,0]-self.min_o)/(self.max_o-self.min_o),\
                                        coeffvar[...,0]/(self.max_o-self.min_o)**2
        
        if coeffmean.shape[0] != x.shape[0] or coeffvar.shape[0] != x.shape[0]:
            raise ValueError('Mean and Variances of coefficients \
                must have same number of samples as test inputs')
        
        timesteps = timescale * self.timesteps
        targets, variances = [], []
        
        for l in range(self.L):
            results = Parallel(n_jobs=-2)(delayed(sindycustom)(X=coeffmean[i,l,0],
                                                               timesteps=timesteps,
                                                               order=self.degree,
                                                               predict=True,
                                                               coeffs=coeffmean[i,l,1:],
                                                               return_std=True,
                                                               coeffcov=np.diag(coeffvar[i,l,1:]),
                                                               Xcov=coeffvar[i,l,0]) \
                                          for i in range(x.shape[0])
                                          )
            
            targets.append(np.vstack([res[0].squeeze() for res in results])*\
                (self.max_o[l] - self.min_o[l])+self.min_o[l]
                )
            variances.append(np.vstack([res[1].squeeze() for res in results])*\
                (self.max_o[l] - self.min_o[l])**0.5
                )
        if highest: return targets[-1],variances[-1]
        return targets,variances