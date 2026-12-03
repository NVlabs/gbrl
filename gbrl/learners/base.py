##############################################################################
# Copyright (c) 2024-2026, NVIDIA Corporation. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
##############################################################################
"""
Base Learner Module

This module provides the abstract base class for all GBRL learners,
defining the interface for interacting with the C++ GBRL backend.
"""
import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch as th

from gbrl.common.utils import (NumericalData, TensorInfo, get_index_mapping,
                               get_tensor_info, is_valid_feature_mapping, numerical_dtype,
                               preprocess_features, resolve_device, to_numpy,
                               validate_monotonic_features_numerical)
from gbrl.learners.common import shap_poly_vectors, uses_adam


MAX_DEPTH = 30
DEFAULT_MAX_DEPTH = 4  # same default as the C++ binding


def _check_policy_dim(output_dim, policy_dim) -> None:
    """policy_dim, when given, must match output_dim in type (and length for lists)."""
    assert policy_dim is None or type(policy_dim) is type(output_dim), \
        "policy_dim and output_dim must be of the same type"
    if isinstance(output_dim, list) and isinstance(policy_dim, list):
        assert len(policy_dim) == len(output_dim), \
            "policy_dim and output_dim lists must have the same length"


def _max_depth(tree_struct: Dict) -> int:
    """Return tree_struct['max_depth'] (default DEFAULT_MAX_DEPTH), checked to be in [0, MAX_DEPTH]."""
    max_depth = tree_struct.get('max_depth', DEFAULT_MAX_DEPTH)
    if (isinstance(max_depth, bool) or not isinstance(max_depth, (int, np.integer)) or
            not 0 <= max_depth <= MAX_DEPTH):
        raise ValueError(f"max_depth must be an integer in [0, {MAX_DEPTH}], got {max_depth!r}")
    return int(max_depth)


def _check_objectives(n_objs, use_control_variates: bool) -> None:
    if not isinstance(n_objs, int) or n_objs < 1:
        raise ValueError("n_objs must be a positive integer")
    if use_control_variates and n_objs > 1:
        raise ValueError("control_variates is not supported with n_objs > 1")


def _lambda_objs(params: Dict, n_objs: int) -> np.ndarray:
    """Per-objective weights from params['lambda_objs'], defaulting to ones."""
    if 'lambda_objs' not in params:
        return np.ones(n_objs, dtype=numerical_dtype)
    lambda_objs = params['lambda_objs']
    assert len(lambda_objs) == n_objs, "Length of lambda_objs must match number of objectives"
    return np.ascontiguousarray(np.array(lambda_objs, dtype=numerical_dtype))


def _feature_weights(params: Dict, input_dim: int) -> np.ndarray:
    """Per-feature split weights from params['feature_weights'] (scalar or array), defaulting to ones."""
    feature_weights = params.get('feature_weights', None)
    if feature_weights is None:
        return np.ones(input_dim, dtype=np.single)
    if isinstance(feature_weights, (int, float)):
        feature_weights = np.full(input_dim, feature_weights, dtype=np.single)
    else:
        feature_weights = to_numpy(feature_weights).flatten()
    assert np.all(feature_weights >= 0), "feature weights contains non-positive values"
    return feature_weights


def _check_monotonic_grow_policy(tree_struct: Dict) -> None:
    grow_policy = tree_struct.get('grow_policy', 'greedy').lower()
    if grow_policy != 'oblivious':
        raise ValueError(f"Monotonic constraints require oblivious grow_policy, got '{grow_policy}'")


class BaseLearner(ABC):
    """
    Abstract base class for gradient boosting tree learners.

    This class defines the fundamental interface for gradient boosting
    learners and serves as a wrapper for the C++ backend.

    Attributes:
        input_dim (int): The number of input features.
        output_dim (int): The number of output dimensions.
        tree_struct (Dict): Dictionary containing tree structure parameters.
        params (Union[Dict, List[Dict]]): Dictionary containing model parameters.
        verbose (int): Verbosity level (0 = silent, 1 = debug).
        device (str): The device the model runs on (e.g., 'cpu' or 'cuda').
        iteration (int): The current training iteration.
        total_iterations (int): Total number of training iterations.
        feature_weights (Union[float, NumericalData]): Feature importance weights.
    """
    def __init__(self,
                 input_dim: int,
                 output_dim: Union[int, List[int]],
                 tree_struct: Dict,
                 params: Dict,
                 policy_dim: Optional[Union[int, List[int]]] = None,
                 verbose: int = 0,
                 device: str = 'cpu'):
        """
        Initializes the BaseLearner.

        Args:
            input_dim (int): Number of input features.
            output_dim (int): Number of output dimensions.
            tree_struct (Dict): Dictionary containing tree
            structure parameters.
            params (Dict): Dictionary containing additional model parameters.
            verbose (int, optional): Verbosity level (0 = silent, 1 = debug).
            Defaults to 0.
            device (str, optional): Device to run the model on
            ('cpu' or 'cuda'). Defaults to 'cpu'.
        """
        _check_policy_dim(output_dim, policy_dim)
        device = resolve_device(device)
        self.tree_struct = {**tree_struct, 'max_depth': _max_depth(tree_struct)}
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.policy_dim = policy_dim if policy_dim is not None else output_dim

        self.device = device
        self.params = {'input_dim': input_dim,
                       'output_dim': output_dim,
                       'policy_dim': self.policy_dim,
                       'split_score_func': params.get('split_score_func', 'Cosine'),
                       'generator_type': params.get('generator_type', 'Quantile'),
                       'use_control_variates': params.get('control_variates', False),
                       'lambda_penalty': params.get('lambda_penalty', 1.0),
                       'n_objs': params.get('n_objs', 1),
                       'verbose': verbose, 'device': device, **self.tree_struct}

        self.n_objs = self.params['n_objs']
        self.validate_obj_labels = params.get('validate_obj_labels')
        _check_objectives(self.n_objs, self.params['use_control_variates'])
        self.lambda_objs = _lambda_objs(params, self.n_objs)

        self.iteration = 0
        self.total_iterations = 0
        self.verbose = verbose
        self.feature_weights = _feature_weights(params, input_dim)
        self.monotonic_constraints = params.get('monotonic_constraints', None)
        if self.monotonic_constraints is not None:
            _check_monotonic_grow_policy(tree_struct)

        self._cpp_model = None
        self.optimizers = None
        self.feature_mapping = None

        self._memory = []

    @abstractmethod
    def reset(self) -> None:
        """Resets the model, reinitializing internal states and parameters."""
        pass

    def _mapping_input(self, inputs: NumericalData) -> NumericalData:
        """Read a 1-D input to a single-feature model as (n_samples, 1)."""
        if getattr(inputs, 'ndim', None) == 1 and self.input_dim == 1:
            return inputs.reshape(-1, 1)
        return inputs

    def _native_models(self) -> List:
        """The trained C++ models (main ensembles only)."""
        raise NotImplementedError

    def _student_models(self) -> List:
        """C++ student models attached by distil(); empty if none."""
        raise NotImplementedError

    def _reject_student(self, what: str, error: type = ValueError) -> None:
        """Reject operations that see only the main ensembles once distil() attached students."""
        if self._student_models():
            raise error(
                f"{what} is not supported when a student model is attached: predict() "
                f"sums the main and student ensembles, but {what} only covers the main one.")

    def _ensure_feature_mapping(self, features: NumericalData) -> None:
        """Compute the numerical/categorical feature mapping from a batch and install it.

        SHAP, monotonic constraints and feature weights use it to map split
        features back to input columns. A batch whose numerical/categorical
        layout differs from the trained model is rejected, and nothing is stored.
        """
        feature_mapping, numerical_mask = get_index_mapping(self._mapping_input(features))
        models = self._native_models()
        metadata = models[0].get_metadata()
        n_num = int(metadata.get('n_num_features', 0))
        n_cat = int(metadata.get('n_cat_features', 0))
        if n_num + n_cat > 0 and not is_valid_feature_mapping(
                (feature_mapping, numerical_mask), self.input_dim, n_num, n_cat):
            raise ValueError(
                f"The given batch does not match the data the model was trained "
                f"on: it expects {n_num} numerical and {n_cat} categorical "
                f"columns. Pass a representative batch.")
        validate_monotonic_features_numerical(self.monotonic_constraints, numerical_mask)
        for model in models:
            model.set_feature_mapping(np.ascontiguousarray(feature_mapping),
                                      np.ascontiguousarray(numerical_mask))
        self.feature_mapping = (feature_mapping, numerical_mask)

    def _install_feature_mapping_once(self, features: NumericalData) -> None:
        if not self._feature_mapping_installed:
            self._ensure_feature_mapping(features)
            self._feature_mapping_installed = True

    def _shap_inputs(self, features: NumericalData, what: str) -> Tuple:
        """(num_features, cat_features, norm_values, base_poly, offset) for the C++ SHAP calls."""
        self._reject_student(what, error=RuntimeError)
        if isinstance(features, th.Tensor):
            features = features.detach().cpu().numpy()
        self._install_feature_mapping_once(features)
        num_features, cat_features = preprocess_features(self._mapping_input(features))
        return (num_features, cat_features, *shap_poly_vectors(self.params['max_depth']))

    def _move_to_device(self, device: Union[str, th.device]) -> None:
        """Move every main and student model to device, all or nothing.

        If CUDA is unavailable the backend stays on CPU and a RuntimeWarning is
        issued; self.device and params['device'] follow the actual device.
        """
        device = resolve_device(device)
        if device == 'cuda' and uses_adam(self.optimizers):
            raise ValueError("Adam models are CPU-only and cannot run on CUDA. Use device='cpu'.")
        models = self._native_models() + self._student_models()
        origin = models[0].get_device()
        moved = []
        try:
            for model in models:
                model.to_device(device)
                moved.append(model)
        except RuntimeError as e:
            for model in moved:
                try:
                    model.to_device(origin)
                except RuntimeError as rollback_error:
                    raise RuntimeError(
                        f"Failed to move model to device '{device}' ({e}), and "
                        f"could not restore it to '{origin}' ({rollback_error}). "
                        f"The learner is now inconsistent and should be reloaded."
                    ) from e
            raise RuntimeError(f"Failed to move model to device '{device}': {e}") from e

        actual_devices = {model.get_device() for model in models}
        if len(actual_devices) != 1:
            raise RuntimeError(f"Models ended up on different devices: {sorted(actual_devices)}")
        actual_device = actual_devices.pop()
        self.device = actual_device
        self.params['device'] = actual_device
        if actual_device != device:
            warnings.warn(
                f"Requested device '{device}' but GBRL is on '{actual_device}'. "
                f"The model and all future reset() calls will use "
                f"'{actual_device}'.", RuntimeWarning, stacklevel=3)

    def step(self, inputs: NumericalData, *args, **kwargs) -> None:
        """Performs a single update step using provided gradients."""

    @abstractmethod
    def fit(self, *args, **kwargs) -> Union[float, List[float]]:
        """
        Trains the model on provided data.

        Returns:
            Union[float, List[float]]: The final loss after training per model.
        """
        pass

    @abstractmethod
    def save(self, filename: str, *args, **kwargs) -> None:
        """
        Saves the model to a file.

        Args:
            filename (str): The filename to save the model to.
        """
        pass

    def export(self, filename: str, modelname: Optional[str] = None,
                export_format: str = 'float', export_type: str = 'full',
                prefix: str = '') -> None:
        # exports model to C
        filename = filename.rstrip('.')
        filename += '.h'
        assert self._cpp_model is not None, "Can't export non-existent model!"
        if modelname is None:
            modelname = ""
        try:
            status = self._cpp_model.export(filename, modelname, export_format, export_type, prefix)
            assert status == 0, "Failed to export model"
        except RuntimeError as e:
            print(f"Caught an exception in GBRL: {e}")

    @classmethod
    @abstractmethod
    def load(cls, filename: str, device: str, *args, **kwargs) -> "BaseLearner":
        """
        Loads a model from a file.

        Args:
            filename (str): Path to the model file.
            device (str): Device to load the model onto.

        Returns:
            BaseLearner: Loaded model instance.
        """
        pass

    @abstractmethod
    def get_schedule_learning_rates(self, *args, **kwargs) -> Union[np.ndarray,
                                                                    Tuple[np.ndarray, ...]]:
        """
        Retrieves the scheduled learning rates.

        Returns:
            Union[int, Tuple[int, ...]]: Learning rate(s).
        """
        pass

    def get_total_iterations(self) -> int:
        """
        Returns the total number of iterations performed.

        Returns:
            int: The total number of iterations.
        """
        return self.total_iterations

    @abstractmethod
    def get_iteration(self, *args, **kwargs) -> Union[int, Tuple[int, ...]]:
        """
        Retrieves the current iteration count.

        Returns:
            Union[int, Tuple[int, ...]]: The current iteration number.
        """
        pass

    @abstractmethod
    def get_num_trees(self, *args, **kwargs) -> Union[int, Tuple[int, ...]]:
        """
        Retrieves the number of trees in the model.

        Returns:
            Union[int, Tuple[int, ...]]: Number of trees.
        """
        pass

    @abstractmethod
    def set_bias(self, bias: Union[NumericalData, float], *args, **kwargs) -> None:
        """
        Sets the bias term for the model.

        Args:
            bias (Union[NumericalData, float]): Bias value(s).
        """
        pass

    @abstractmethod
    def set_feature_weights(self, feature_weights: Union[NumericalData, float], *args, **kwargs) -> None:
        """
        Sets the feature importance weights.

        Args:
            feature_weights (Union[NumericalData, float]): Feature weights.
        """
        pass

    @abstractmethod
    def get_bias(self, *args, **kwargs) -> Union[np.ndarray, Tuple[np.ndarray, ...], float]:
        """
        Retrieves the model bias.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, ...]]: Bias values.
        """
        pass

    @abstractmethod
    def get_feature_weights(self, *args, **kwargs) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        Retrieves the feature importance weights.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, ...]]: Feature weights.
        """
        pass

    @abstractmethod
    def get_device(self, *args, **kwargs) -> Union[str, Tuple[str, ...]]:
        """
        Retrieves the current device the model is running on.

        Returns:
            Union[str, Tuple[str, ...]]: Device (e.g., 'cpu', 'cuda').
        """
        pass

    @abstractmethod
    def print_tree(self, tree_idx: int, *args, **kwargs) -> None:
        """
        Prints the structure of a specific decision tree.

        Args:
            tree_idx (int): Index of the tree.
        """
        pass

    @abstractmethod
    def plot_tree(self, tree_idx: int, filename: str, *args, **kwargs) -> None:
        """
        Plots a decision tree and saves it to a file.

        Args:
            tree_idx (int): Index of the tree.
            filename (str): Path to save the tree visualization.
        """
        pass

    @abstractmethod
    def tree_shap(self, tree_idx: int, features: NumericalData, *args, **kwargs) -> \
            Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        Computes SHAP values for a specific tree.

        Implementation based on - https://github.com/yupbank/linear_tree_shap
        See Linear TreeShap, Yu et al, 2023, https://arxiv.org/pdf/2209.08192
        Args:
            tree_idx (int): tree index
            features (NumericalData):

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, ...]]: shap values
        """
        pass

    @abstractmethod
    def shap(self, features: NumericalData, *args, **kwargs) -> \
            Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        Computes SHAP values for the entire model.

        Uses Linear tree shap for each tree in the ensemble (sequentially)
        Implementation based on - https://github.com/yupbank/linear_tree_shap
        See Linear TreeShap, Yu et al, 2023, https://arxiv.org/pdf/2209.08192
        Args:
            features (NumericalData):

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, ...]]: shap values
        """
        pass

    @abstractmethod
    def set_device(self, device: Union[str, th.device], *args, **kwargs) -> None:
        """
        Sets the device the model should run on.

        Args:
            device (Union[str, th.device]): Target device.
        """
        pass

    @abstractmethod
    def predict(self, *args, **kwargs) -> Union[NumericalData, Tuple[NumericalData, ...]]:
        """
        Generates predictions using the trained model.

        Returns:
            NumericalData: Model predictions.
        """
        pass

    @abstractmethod
    def distil(self, *args, **kwargs) -> Tuple[float, Dict]:
        """
        Distills the model into a smaller, simplified version.

        Returns:
            Tuple[float, Dict]: Final loss and updated parameters.
        """
        pass

    def copy(self):
        """
        Creates a copy of the model instance.

        Returns:
            BaseLearner: A copy of the model.
        """
        return self.__copy__()

    @abstractmethod
    def print_ensemble_metadata(self) -> None:
        """Prints metadata information about the entire ensemble."""
        pass

    @abstractmethod
    def __copy__(self) -> "BaseLearner":
        """Creates and returns a copy of the learner instance."""
        pass

    def transform_data(self, data: Optional[NumericalData]) -> Optional[Union[np.ndarray, TensorInfo]]:
        """
        Transforms input data to match the model's expected format.

        Args:
            data (NumericalData): Input data to be transformed.
        """
        if data is None:
            return data

        if self.device == 'cpu' and isinstance(data, th.Tensor):
            data = data.to(self.device)

        if isinstance(data, th.Tensor):
            # .float()/.contiguous() may create a temporary; keep it alive in
            # _memory, otherwise the native call reads a freed buffer.
            data = data.float().contiguous()
            self._memory.append(data)
            tensor_data = get_tensor_info(data)
            self._memory.append(tensor_data)
            return tensor_data

        return np.ascontiguousarray(data).astype(numerical_dtype)
