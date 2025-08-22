import numpy as np
import gpflow
from gpflow.kernels import SquaredExponential,Matern52,Matern32
from gpflow import optimizers
from gpflow.utilities import deepcopy
from gpflow.functions import Polynomial, Constant
from typing import List, Optional, Any, Tuple
from gpflow import set_trainable

from joblib import Parallel,delayed
import matplotlib.pyplot as plt
from matplotlib import rc
from joblib import Parallel,delayed
from gpflow.models import GPR
import sys
from multifidelity_timeseries.utils.special_interp import *
from multifidelity_timeseries.utils.helper_functions import sindycustom,sindydefault
from multifidelity_timeseries.utils.plot_coeff_parity import *
class SINDyTimeSeries():
    """
    A class for modeling time series data using Gaussian Process regression with GPFlow.

    Attributes:
        inputs (np.ndarray): Input data.
        targets (np.ndarray): Target data.
        scale (Optional[Any]): Scaling information for inputs. Defaults to None.
        oscale (Optional[Any]): Scaling information for outputs. Defaults to None.
        mean_function (str): Type of mean function. Defaults to 'constant'.
        timescale (float): Scaling factor for time. Defaults to 1.0.
        degree (int): Degree of SINDy polynomial. Defaults to 2.

    Methods:
        optimize(self, n_restarts=50):
            Optimizes the Gaussian process regression models.

        predict(self, x:np.ndarray, timescale:Optional[float]=1.0) -> Tuple[np.ndarray, np.ndarray]:
            Predicts target values for given inputs.
    """
    def __init__(self,
                 inputs: np.ndarray,
                 targets: np.ndarray,
                 scale: Optional[Any] = None,
                 oscale: Optional[Any] = None,
                 mean_function = 'constant',
                 interp: Optional[str] = 'fourier',
                 timescale: Optional[float] = 1.0,
                 degree: Optional[int] = 2,
                 kerneltype: Optional[str] = 'ARD-SE',
                 meantype: Optional[str] = 'none',
                 threshold: Optional[float] = 0.01,
                 max_iter: Optional[int] = 200,
                 alpha: Optional[float] = 0.1,
                 featuretype = 'poly') -> None:
        """
        Initializes the GPFlowSINDyTimeSeries instance.

        Args:
            inputs (np.ndarray): Input data.
            targets (np.ndarray): Target data.
            scale (Optional[Any]): Scaling information for inputs. Defaults to None.
            oscale (Optional[Any]): Scaling information for outputs. Defaults to None.
            mean_function (str): Type of mean function. Defaults to 'constant'.
            interp (Optional,str): Interpolation method, either 'fourier' or 'legendre'. Defaults to 'fourier'.
            timescale (Optional,float): Scaling factor for time. Defaults to 1.0.
            degree (Optional,int): Degree of interpolation. Defaults to 2.
            kerneltype (Optional,str): 'ARD-SE' or 'Matern52' or 'Matern32'.
            meantype (Optional, str): 'none' or 'constant' or 'linear'.
        Raises:
            AssertionError: If the number of inputs and targets are not equal.
        """
        assert inputs.shape[0] == targets.shape[0], 'Unequal number of inputs and targets!'
        
        self.dim = inputs.shape[1]
        self.N = inputs.shape[0]
        
        
        if oscale is None:
            oscale= np.array([np.min(targets),np.max(targets)])
        else:
            assert len(oscale) == 2,'Output scale incorrect, supply 2 values'
        
        if scale is None:
            self.mins, self.maxs = np.min(inputs,axis=0), np.max(inputs,axis=0)
        else:
            assert scale.shape == (inputs.shape[1],2)
            self.mins, self.maxs = scale[:,0], scale[:,1]
        self.inputs = (inputs - self.mins)/(self.maxs - self.mins)
        
        assert interp in ['fourier','legendre'], 'Only Fourier and Legendre interpolation implemented'
        
        self.interp = interp
        self.featuretype = featuretype
        
        self.timesteps = timescale*np.arange(targets.shape[1])
        
        self.targets0 = targets[:,0]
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
        assert meantype in ['none','constant','linear']
        self.meantype = meantype
        
        self._transform_targets(threshold,max_iter,alpha,featuretype)
        self._scale_targets()
        self._initialize()
        return
    
    def _transform_targets(self,threshold,max_iter,alpha,featuretype) -> None:
        """
        Transforms the target data.
        """
        results = Parallel(n_jobs=-2)(delayed(sindycustom)(X=self.targets[i,:],
                                                  timesteps=self.timesteps,
                                                  order=self.degree,
                                                  max_iter=max_iter,
                                                  threshold=threshold,
                                                  alpha=alpha,
                                                  featuretype=featuretype)\
                                      for i in range(self.N))
        
        self.targets_coeff =np.vstack([res.squeeze() for res in results])
        self.targets_coeff_initial = np.hstack([self.targets0.reshape(-1,1),\
                                                self.targets_coeff])
        self.dimcoeff = self.targets_coeff_initial.shape[1]
        return
    
    def _scale_targets(self) -> None:
        """
        Scales the coefficients.
        """
        self.mins_t,self.maxs_t = np.min(self.targets_coeff_initial.copy(),axis=0),\
                                  np.max(self.targets_coeff_initial.copy(),axis=0) #np.repeat(0,self.dimcoeff),np.repeat(1,self.dimcoeff)
        
        
        self.targets_coeff_initial = (self.targets_coeff_initial.copy() - self.mins_t)/\
                                     (self.maxs_t-self.mins_t)
        
        return
    
    def _initialize(self) -> None:
        """
        Initializes the Gaussian process regression models.
        """
        self.models = []
        for d in range(self.dimcoeff):
            kernel = self.kernel_fn(lengthscales=list(0.5 * np.ones(self.dim)))
            model = GPR((self.inputs, self.targets_coeff_initial[:,d].reshape(-1,1)), kernel=kernel)
            # set_trainable(model.likelihood,False)
            self.models.append(deepcopy(model))
            
        return
    
    def _reinitialize(self,d,nugget = 1E-06) -> None:
        """
        Re-initializes the Gaussian process regression models for restarts.
        
        Args:
            d: Index of the model.
        """
        lengthscales = np.repeat(0.5,self.dim) + 2*np.random.rand(self.dim)
        
        if self.meantype == 'none':
            mean_fn =  None
        elif self.meantype == 'constant':
            mean_fn = Constant()
        elif self.meantype == 'linear':
            mean_fn = Polynomial(1,self.inputs.shape[1],1)
                
        assert d < self.dimcoeff,'Only %d unique targets!'%self.dimcoeff
        kernel = self.kernel_fn(lengthscales=list(lengthscales))
        model = GPR((self.inputs, self.targets_coeff_initial[:,d].reshape(-1,1)), kernel=kernel,
                                  noise_variance = nugget,mean_function = mean_fn)
        set_trainable(model.likelihood,False)

        self.models[d] = deepcopy(model)
        return
    
    def optimize(self,n_restarts = 50,nugget=1E-06):
        """
        Optimizes the Gaussian process regression models.
        
        Args:
            n_restarts (int): Number of restarts for optimization. Defaults to 50.
        """
        for d in range(self.dimcoeff):
            fun0 =np.inf
            for _ in range(n_restarts):
                self._reinitialize(d,nugget=nugget)
                
                opt = optimizers.Scipy()
                
                try:
                    res = opt.minimize(self.models[d].training_loss, 
                                    self.models[d].trainable_variables,  
                                    options=dict(maxiter=1000))
                    if res.fun < fun0:
                        fun0 = res.fun
                        tempmodel = deepcopy(self.models[d])
                    else:
                        self.models[d] = deepcopy(tempmodel)
                except:
                    pass
                
            print('Objective for Coefficient %d:%g' % (d+1, fun0), flush=True)
            
        return
    
    def predict_representation(self,
                              x:np.ndarray,
                              plot_parity = False,
                              ground_truth:Optional[np.ndarray] = None) ->Tuple[np.ndarray,np.ndarray]:
        
        if x.ndim == 1:
            x = x.reshape(1, -1)
        else:
            assert x.shape[1] == self.dim
        
        x = (x - self.mins) / (self.maxs - self.mins)
        
        coeffmean,coeffvar = np.zeros((x.shape[0],self.dimcoeff)),\
                             np.zeros((x.shape[0],self.dimcoeff))

        for d in range(self.dimcoeff):
            coeffmean[:,d] = self.models[d].predict_y(x)[0].numpy().flatten()
            coeffvar[:,d] = self.models[d].predict_y(x)[1].numpy().flatten()
        
        
        coeffmean = coeffmean*(self.maxs_t-self.mins_t) + self.mins_t
        coeffvar = coeffvar*(self.maxs_t-self.mins_t)**2
        
        if plot_parity:
            if ground_truth is None:
                raise ValueError('Supply ground-truth for parity plots!')
            plot_sindycoeff_parity(ground_truth,coeffmean,coeffvar)
        return coeffmean,coeffvar
    
    def predict(self,
                x:np.ndarray,
                coeffmean: Optional[np.ndarray] = None,
                coeffvar: Optional[np.ndarray] = None,
                timescale:Optional[float]=1.0) -> Tuple[np.ndarray,np.ndarray]:
        """
        Predicts target values for given inputs.

        Args:
            x (np.ndarray): Input data.
            timescale (Optional[float]): Scaling factor for time. Defaults to 1.0.

        Returns:
            Tuple[np.ndarray,np.ndarray]: Predicted targets and their variances.
        """
        if coeffmean is None or coeffvar is None:
            coeffmean,coeffvar = self.predict_representation(x)
        
        # This is unforunately repeated, but we need to re-re-scale the initial value 
        # to (0,1) before using it as the initial condition 
        coeffmean[:,0],coeffvar[:,0] = (coeffmean[:,0]-self.min_o)/(self.max_o-self.min_o),\
                                        coeffvar[:,0]/(self.max_o-self.min_o)**2
        
        if coeffmean.shape[0] != x.shape[0] or coeffvar.shape[0] != x.shape[0]:
            raise ValueError('Mean and Variances of coefficients \
                must have same number of samples as test inputs')
        
        timesteps = timescale*self.timesteps
        
        results = Parallel(n_jobs=-2)(delayed(sindycustom)(X=coeffmean[i,0],\
            timesteps=timesteps,\
                order=self.degree,\
                    predict=True,
                        coeffs=coeffmean[i,1:],\
                            return_std=True,
                                coeffcov=np.diag(coeffvar[i,1:]),\
                                    Xcov=coeffvar[i,0],
                                    featuretype=self.featuretype) \
                                        for i in range(x.shape[0])
                                        )
        
        targets,variances = np.vstack([res[0].squeeze() for res in results]),\
                            np.vstack([res[1].squeeze() for res in results])
        
        return targets*(self.max_o - self.min_o)+self.min_o,variances*(self.max_o - self.min_o)**2