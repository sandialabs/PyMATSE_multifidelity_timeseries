import numpy as np
import gpflow
from gpflow.kernels import SquaredExponential,Matern52,Matern32
from gpflow import optimizers
from gpflow.utilities import parameter_dict, multiple_assign,deepcopy
from gpflow.functions import Linear, Polynomial, Constant
from typing import List, Optional, Any, Tuple
import tensorflow as tf
import tensorflow_probability as tfp
from gpflow import set_trainable


class GPFlowMultiFidelityRegression():
    """A class for multi-fidelity Gaussian process regression using GPFlow."""
    
    def __init__(self,
                 inputs: List[np.ndarray],
                 targets: List[np.ndarray],
                 scale: Optional[Any] = None,
                 order: int = 2,
                 meantype = 'constant',
                 kerneltype  ='Matern52',
                 time_series: bool = False,
                 pruned: Optional[np.ndarray] = None) -> None:
        """
        Initializes the GPFlowMultiFidelityRegression class.

        Args:
            inputs (List[np.ndarray]): List of input data arrays for each fidelity level.
            targets (List[np.ndarray]): List of target data arrays for each fidelity level.
            scale (Optional[Any]): Scale parameter. Defaults to None.
            order (int): Order of the model (2 or 4). Defaults to 2.
            mean_function (str): Type of mean function ('constant' or 'linear' or 'quadratic'). Defaults to constant.
            kerneltype (str): Type of kernel ('ARD-SE' or 'Matern52' or 'Matern32'). defaults to 'Matern52'
            time_series (bool): Whether the data is time-series. Defaults to False.
                                Times-series data must have the same inputs at all levels!
                                No checks are made to ensure this - so it's the user's responsibility to make sure.
                                Please don't complain when you use heterogeneous time-series data, and it doesn't work
                                Because of course it won't
        """
        # Initializations
        assert len(inputs) == len(targets)
        self.L = len(inputs)
        inputs_mf = [inputs[0]]
        
        assert isinstance(inputs[0], np.ndarray)
        assert isinstance(targets[0], np.ndarray)
            
        self.dim = inputs[0].shape[1]
        
        for l in range(1, self.L):
            assert isinstance(inputs[l], np.ndarray)
            assert isinstance(targets[l], np.ndarray)
            assert inputs[l].shape[0] == targets[l].shape[0]
            assert inputs[l].shape[1] == self.dim
            assert targets[l].shape[1] == 1, 'This is Single-output MultiFidelity Model!'
            inputs_mf.append(np.hstack([inputs[l], targets[l-1][:inputs[l].shape[0], :]]))
        
        self.inputs = inputs_mf
        
        if scale is None:
            self.mins = np.min(np.vstack([np.min(inputs[l], axis=0) for l in range(self.L)]),axis=0)
            self.maxs = np.max(np.vstack([np.max(inputs[l], axis=0) for l in range(self.L)]),axis=0)
        else:
            assert scale.ndim == 2 and scale.shape[1] == 2
            self.mins, self.maxs = scale[:,0], scale[:,1]
        
        
        self._initialize_targets(targets=targets,pruned=pruned)
        self.time_series = True if time_series else False
        if order not in [2, 4]:
            raise ValueError("Order must be either 2 or 4")
        self.order = order
        
        if meantype not in ['constant','linear','none']:
            raise ValueError('Only zero, constant and linear trends implemented')
        self.meantype = meantype
        
        if kerneltype not in ['ARD-SE','Matern52','Matern32']:
            raise ValueError('Only ARD-SE,ARD-Matern52 and ARD-Matern32 are implemented')
        
        if kerneltype == 'ARD-SE':
            self.kernel_fn = SquaredExponential
        elif kerneltype == 'Matern52':
            self.kernel_fn = Matern52
        elif kerneltype == 'Matern32':
            self.kernel_fn = Matern32
        
        self._scale()
        self._initialize()
        
        
        return
    
    def _scale(self) -> None:
        """
        Scales the inputs.
        """
        self.inputs[0] = (self.inputs[0].copy() - self.mins) / (self.maxs - self.mins)
        
        for l in range(1, self.L):
            temp = (self.inputs[l][:,:-1].copy() - self.mins) / (self.maxs - self.mins)
            assert (temp >= 0).all() and (temp <= 1).all()
            temp_t = self.targets[l-1]
            assert (temp_t >= 0).all() and (temp_t <= 1).all()
            self.inputs[l] = np.hstack([temp.copy(), temp_t[:temp.shape[0], :]])
        
        return
    
    def _initialize_targets(self, 
                            targets: List[np.ndarray], 
                            pruned: Optional[np.ndarray] = None) -> None:
        """
        Initializes the target arrays and their scaling factors.

        Args:
            targets (List[np.ndarray]): List of target data arrays for each fidelity level.
            pruned (Optional[np.ndarray]): Pruned outputs list.
        """
        min_t, max_t = np.zeros(self.L), np.zeros(self.L)
        if pruned is None:
            for l in range(self.L):
                min_t[l], max_t[l] = np.min(targets[l]), np.max(targets[l])
        else:
            pruned = np.array(pruned, dtype=int)
            if len(pruned) != self.L:
                raise ValueError('Pruned outputs list must be equal to number of fidelities!')
            for l in range(self.L):
                if not pruned[l]:
                    min_t[l], max_t[l] = np.min(targets[l]), np.max(targets[l])
                else:
                    min_t[l], max_t[l] = 0.0, 1.0
        self.min_t, self.max_t = np.repeat(np.min(min_t), self.L), np.repeat(np.max(max_t), self.L)
        
        self.targets = [(targets[l].copy() - self.min_t[l]) / (self.max_t[l] - self.min_t[l]) for l in range(self.L)]
    
    def _initialize(self) -> None:
        """
        Initializes the Gaussian process regression models.
        """
        self.models = []
        self.kernels = []
        kernel = self.kernel_fn(lengthscales=list(0.5 * np.ones(self.dim)))
        model = gpflow.models.GPR((self.inputs[0], self.targets[0]), kernel=kernel)

        self.models.append(model)
        self.kernels.append(kernel) 
        for l in range(1, self.L):
            kernel = self.kernel_fn(lengthscales=[0.5], active_dims=[self.dim]) * \
                     self.kernel_fn(lengthscales=list(0.5 * np.ones(self.dim)), active_dims=list(range(self.dim))) + \
                     self.kernel_fn(lengthscales=list(0.5 * np.ones(self.dim)), active_dims=list(range(self.dim)))
            model = gpflow.models.GPR((self.inputs[l], self.targets[l]), kernel=kernel,
                                      mean_function=None)
            self.models.append(model)
            self.kernels.append(kernel) 
            
        return
    
    def _get_mean_function(self):
        """
        Returns the mean function based on the mean type.

        Returns:
            Callable: Mean function.
        """
        if self.meantype == 'none':
            return None
        elif self.meantype == 'constant':
            return Constant()
        elif self.meantype == 'linear':
            return Polynomial(1, self.dim, 1)
    
    def _reinitialize(self, fidelity, targets):
        """
        Reinitializes the Gaussian process regression model for a specific fidelity level.

        Args:
            fidelity (int): Fidelity level.
            targets (np.ndarray): Target data array.
        """
        rand = np.random.rand
        lengthscale_f = 1 + 4*rand()
        lengthscales = np.repeat(1,self.dim) + 4*rand()
        variance = np.var(self.targets[fidelity])
        mean_fn = self._get_mean_function()
        if fidelity != 0:
            inputs_augmented = np.hstack([self.inputs[fidelity][:,:-1], targets.reshape(-1, 1)])
            kernel_o = self.kernel_fn(variance = variance,
                                      lengthscales=[lengthscale_f], active_dims=[self.dim])
            kernel_i = self.kernel_fn(variance = variance,
                                      lengthscales=list(lengthscales), active_dims=list(range(self.dim))) 
            kernel_d = self.kernel_fn(variance = variance,
                                      lengthscales=list(lengthscales), active_dims=list(range(self.dim)))
            # set_trainable(kernel_o.variance,False)
            kernel = kernel_o*kernel_i+kernel_d
            self.models[fidelity] = gpflow.models.GPR((inputs_augmented, self.targets[fidelity]),
                                                      kernel=kernel, 
                                                      noise_variance=1E-04,
                                                      mean_function = mean_fn)
            set_trainable(self.models[fidelity].likelihood,False)
        else:
            kernel = self.kernel_fn(variance = variance,
                                    lengthscales=list(lengthscales), active_dims=list(range(self.dim)))
            self.models[fidelity] = gpflow.models.GPR((self.inputs[fidelity], self.targets[fidelity]),
                                                      kernel=kernel, 
                                                      noise_variance=1E-04,
                                                      mean_function = mean_fn)
            set_trainable(self.models[fidelity].likelihood,False)
        return
    
    def optimize(self, n_restarts=10) -> None: 
        """
        Optimizes the Gaussian process regression models.

        Args:
            n_restarts (int): Number of restarts for optimization.
        """
        targets, variances = None, None
         
        for l in range(self.L):
            
            if l >= 1:
                if self.time_series:
                    targets, variances = self._recursive_gen_Y_timeseries(l, targets, variances)
                else:
                    print('Not timeseries', flush=True)
                    targets = self._recursive_gen_Y(l)
            
            fun0 = np.inf
            tempmodel = deepcopy(self.models[l])
            for _ in range(n_restarts):
                self._reinitialize(l, targets=targets)
                opt = optimizers.Scipy()
                
                try:
                    res = opt.minimize(self.models[l].training_loss, 
                                    self.models[l].trainable_variables,  
                                    options=dict(maxiter=1000))
                    if res.success and res.fun < fun0:
                        fun0 = res.fun
                        tempmodel = deepcopy(self.models[l])
                    else:
                        self.models[l] = deepcopy(tempmodel)
                except:
                    pass
                
            print('Objective for Time-step/fidelity %d:%g' % (l+1, fun0), flush=True)
        return
    
    def _recursive_gen_Y_timeseries(self, t, targets0=None, variances0=None):
        """
        Generates targets recursively for time-series data.

        Args:
            t (int): Time-step.
            targets0 (Optional[np.ndarray]): Previous targets.
            variances0 (Optional[np.ndarray]): Previous variances.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Generated targets and variances.
        """
        l = t - 1
        xf = self.inputs[t][:,:-1]
        if l == 0:
            
            targets0 = self.models[l].predict_y(xf)[0].numpy().flatten()
            variances0 = self.models[l].predict_y(xf)[1].numpy().flatten()
        else:
            assert targets0 is not None and variances0 is not None
            
            inputs_augmented = np.hstack([xf, targets0.reshape(-1, 1)])
            targets = self.models[l].predict_y(inputs_augmented)[0].numpy().flatten()
            variances = self.models[l].predict_y(inputs_augmented)[1].numpy().flatten()
            if self.order == 2:
                jacmean, hesstargets, hessvariances = self._gradients(inputs_augmented, l)
                targets = targets + 1/2 * hesstargets * variances0
                variances = variances + (jacmean**2 + 1/2 * hessvariances) * variances0
            
            elif self.order == 4:
                jacmean, hesstargets, grad4mean,\
                    hessvariances, grad4variance = self._gradients(inputs_augmented, l)
                
                targets = targets + 1/2 * hesstargets * variances0 + 1/8 * grad4mean * variances0**2
                variances = variances + (jacmean**2 + 1/2 * hessvariances) * variances0 + \
                            (1/2 * hesstargets**2 + 1/24 * grad4variance) * 3 * variances0**2
            
            variances0 = variances.copy()
            targets0 = targets.copy()
        
        return targets0.copy(),variances0
    
    def _recursive_gen_Y(self, fidelity):
        """
        Generates targets recursively.

        Args:
            fidelity (int): Fidelity level.

        Returns:
            np.ndarray: Generated targets.
        """
        print(fidelity)
        
        # 'targets' not the same as self.targets! 
        l=0
        xf = self.inputs[fidelity][:,:-1]
        targets0 = self.models[l].predict_y(xf)[0].numpy().flatten()
        variances0 = self.models[l].predict_y(xf)[1].numpy().flatten()
        
        # Setting up for the next fidelity
        for l in range(1, fidelity):
            # targets0 = (targets0.copy() - self.min_t)/(self.max_t - self.min_t)
            inputs_augmented = np.hstack([xf, targets0.reshape(-1, 1)])
            
            targets = self.models[l].predict_y(inputs_augmented)[0].numpy().flatten()
            variances = self.models[l].predict_y(inputs_augmented)[1].numpy().flatten()
            
            if self.order == 2:
                jacmean, hesstargets, hessvariances = self._gradients(inputs_augmented, l)
                targets = targets + 1/2 * hesstargets * variances0
                variances = variances + (jacmean**2 + 1/2 * hessvariances) * variances0
            
            elif self.order == 4:
                jacmean, hesstargets, grad4mean,\
                    hessvariances, grad4variance = self._gradients(inputs_augmented, l)
                
                targets = targets + 1/2 * hesstargets * variances0 + 1/8 * grad4mean * variances0**2
                variances = variances + (jacmean**2 + 1/2 * hessvariances) * variances0 + \
                            (1/2 * hesstargets**2 + 1/24 * grad4variance) * 3 * variances0**2
            
            variances0 = variances.copy()
            targets0 = targets.copy()
        
        
        return targets0.copy()  # (targets0.copy()-self.min_t)/(self.max_t-self.min_t)
    
    def predict(self,
                x: np.ndarray,
                highest: Optional[bool] = False) -> Tuple[List, List]:
        """
        Predicts using the trained models.

        Args:
            x (np.ndarray): Input data array.
            highest (Optional[bool]): Whether to return the highest value. Defaults to False.

        Returns:
            Tuple[List, List]: Predicted mean and variances.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        else:
            assert x.shape[1] == self.dim
        
        x = (x - self.mins) / (self.maxs - self.mins)
        
        mu = []
        var = []
        l=0
        # 'targets' not the same as self.targets! 
        xf = x.copy()
        targets0 = self.models[l].predict_y(xf)[0].numpy().flatten()
        variances0 = self.models[l].predict_y(xf)[1].numpy().flatten()
        
        mu.append(targets0* (self.max_t[l] - self.min_t[l]) + self.min_t[l])
        var.append(variances0* (self.max_t[l] - self.min_t[l])**2)
        
        # Setting up for the next fidelity
        for l in range(1, self.L):
            # targets0 = (targets0.copy() - self.min_t)/(self.max_t - self.min_t)
            inputs_augmented = np.hstack([xf, targets0.reshape(-1, 1)])
            targets = self.models[l].predict_y(inputs_augmented)[0].numpy().flatten()
            variances = self.models[l].predict_y(inputs_augmented)[1].numpy().flatten()
            if self.order == 2:
                jacmean, hesstargets, hessvariances = self._gradients(inputs_augmented, l)
                targets = targets + 1/2 * hesstargets * variances0
                variances = variances + (jacmean**2 + 1/2 * hessvariances) * variances0
            
            elif self.order == 4:
                jacmean, hesstargets, grad4mean,\
                    hessvariances, grad4variance = self._gradients(inputs_augmented, l)
                
                targets = targets + 1/2 * hesstargets * variances0 + 1/8 * grad4mean * variances0**2
                variances = variances + (jacmean**2 + 1/2 * hessvariances) * variances0 + \
                            (1/2 * hesstargets**2 + 1/24 * grad4variance) * 3 * variances0**2
            
            variances0 = variances.copy()
            targets0 = targets.copy()
            
            mu.append(targets0 * (self.max_t[l] - self.min_t[l]) + self.min_t[l])
            var.append(variances0 * (self.max_t[l] - self.min_t[l])**2)
        
        if highest: 
            return mu[-1],var[-1]
        else:
            return mu, var
    
    def _gradients(self, x, l):
        """
        Computes gradients.

        Args:
            x (Any): Input data.
            l (int): Fidelity level.

        Returns:
            Tuple: Gradients.
        """
        x = tf.Variable(tf.convert_to_tensor(x), trainable=True)
        if self.order == 2:
            with tf.GradientTape() as gg:
                gg.watch(x)
                with tf.GradientTape() as g:
                    g.watch(x)
                    mu = self.models[l].predict_y(x)[0]
                dmu_dx = g.batch_jacobian(mu, x)
                dmu_dx = tf.squeeze(dmu_dx, 1)
            d2mu_dx2 = gg.batch_jacobian(dmu_dx, x)
            
            with tf.GradientTape() as gg:
                gg.watch(x)
                with tf.GradientTape() as g:
                    g.watch(x)
                    var = self.models[l].predict_y(x)[1]
                dvar_dx = g.batch_jacobian(var, x)
                dvar_dx = tf.squeeze(dvar_dx, 1)
            d2var_dx2 = gg.batch_jacobian(dvar_dx, x)
            
            return dmu_dx.numpy()[:, -1], d2mu_dx2.numpy()[:, -1, -1], \
                   d2var_dx2.numpy()[:, -1, -1]
        
        elif self.order == 4:
            
            with tf.GradientTape() as gggg:
                gggg.watch(x)
                with tf.GradientTape() as ggg:
                    ggg.watch(x)
                    with tf.GradientTape() as gg:
                        gg.watch(x)
                        with tf.GradientTape() as g:
                            g.watch(x)
                            mu = self.models[l].predict_y(x)[0]
                        dmu_dx = g.batch_jacobian(mu, x)
                        dmu_dx = tf.squeeze(dmu_dx, 1)
                    d2mu_dx2 = gg.batch_jacobian(dmu_dx, x)
                d3mu_dx3 = ggg.batch_jacobian(d2mu_dx2, x)
            d4mu_dx4 = gggg.batch_jacobian(d3mu_dx3, x)
            
            with tf.GradientTape() as gggg:
                gggg.watch(x)
                with tf.GradientTape() as ggg:
                    ggg.watch(x)
                    with tf.GradientTape() as gg:
                        gg.watch(x)
                        with tf.GradientTape() as g:
                            g.watch(x)
                            var = self.models[l].predict_y(x)[1]
                        dvar_dx = g.batch_jacobian(var, x)
                        dvar_dx = tf.squeeze(dvar_dx, 1)
                    d2var_dx2 = gg.batch_jacobian(dvar_dx, x)
                d3var_dx3 = ggg.batch_jacobian(d2var_dx2, x)
            d4var_dx4 = gggg.batch_jacobian(d3var_dx3, x)
            
            return dmu_dx.numpy()[:, -1], d2mu_dx2.numpy()[:, -1, -1], d4mu_dx4.numpy()[:, -1, -1, -1, -1], \
                   d2var_dx2.numpy()[:, -1, -1], d4var_dx4.numpy()[:, -1, -1, -1, -1]