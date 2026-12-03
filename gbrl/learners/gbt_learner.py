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
Gradient Boosted Tree Learner Module

This module provides the GBTLearner class, which wraps the C++ GBRL backend
for single gradient boosted tree models. It supports training, prediction,
SHAP computation, and model serialization.
"""
import os
import warnings
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch as th

from gbrl import GBRL_CPP
from gbrl.common.utils import (NumericalData, concatenate_arrays, ensure_leaf_tensor_or_array,
                               is_valid_feature_mapping, numerical_dtype, prepare_objective_labels,
                               preprocess_features, process_monotonic_constraints, to_cpp_vector,
                               to_numpy, validate_monotonic_features_numerical,
                               validate_monotonic_optimizer_compat, validate_optimizer_ranges)
from gbrl.learners.base import BaseLearner
from gbrl.learners.common import (check_trees_to_keep, compress_model, remaining_schedule,
                                  train_student, tree_struct_from_metadata, uses_adam)


def warn_on_projection_limit(cpp_model) -> None:
    """Warn if a monotonic projection stopped at its pass limit.

    The leaf values still satisfy the constraints, but may not be the closest
    values that do.
    """
    n_hits = cpp_model.get_monotonic_nonconverged()
    if n_hits > 0:
        warnings.warn(
            f"{n_hits} monotonic projection(s) hit the pass limit. Leaf values "
            f"satisfy the constraints but may not be the closest values that do.",
            RuntimeWarning, stacklevel=3)


def _check_linear_scheduler_supported(optimizers: List[Dict], grow_policy: str, device: str) -> None:
    """The CUDA backend supports linear LR schedules for oblivious trees only."""
    if device != 'cuda' or grow_policy == 'oblivious':
        return
    for opt in optimizers:
        scheduler = opt.get('scheduler', 'Const')
        init_lr = opt.get('init_lr', opt.get('lr', 1.0))
        if ((isinstance(scheduler, str) and scheduler.lower() == 'linear') or
                (isinstance(init_lr, str) and 'lin_' in init_lr)):
            raise ValueError(
                f"Linear LR scheduler is not supported with grow_policy='{grow_policy}' on GPU. "
                "Use scheduler='Const' or switch to grow_policy='oblivious'.")


def _monotonic_constraint_arrays(constraints, policy_dim, input_dim
                                 ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return (feature_idx, output_idx, directions) for the C++ model, or None."""
    if constraints is None:
        return None
    arrays = process_monotonic_constraints(constraints, policy_dim=policy_dim, input_dim=input_dim)
    return arrays if len(arrays[0]) > 0 else None


def _monotonic_constraints_from_cpp(cpp_model, metadata: Dict) -> Optional[Dict]:
    """Rebuild the user-facing constraint dict {feature: (direction, [outputs])}."""
    if int(metadata.get('n_mono_constraints', 0)) == 0:
        return None
    constraints = {}
    for feature, output, direction in zip(*(a.tolist() for a in cpp_model.get_monotonic_constraints())):
        direction = 'increasing' if direction == 1 else 'decreasing'
        if feature not in constraints:
            constraints[feature] = (direction, [output])
        elif constraints[feature][0] != direction:
            raise RuntimeError(f"Loaded model has conflicting monotonic directions for feature {feature}")
        else:
            constraints[feature][1].append(output)
    return constraints


def _params_from_metadata(metadata: Dict, tree_struct: Dict, device: str) -> Dict:
    keys = ('input_dim', 'output_dim', 'policy_dim', 'split_score_func', 'generator_type',
            'use_control_variates', 'verbose', 'lambda_penalty', 'n_objs')
    return {**{key: metadata[key] for key in keys}, 'device': device, **tree_struct}


class GBTLearner(BaseLearner):
    """
    GBTLearner is a gradient boosted tree learner that utilizes a C++ backend
    for efficient computation.
    It supports training, prediction, saving, loading,
    and SHAP value computation.
    """
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 tree_struct: Dict,
                 optimizers: Union[Dict, List],
                 params: Dict,
                 policy_dim: Optional[int] = None,
                 verbose: int = 0,
                 device: str = 'cpu',
                 name: str = 'GBRL'):
        """
        Initializes the GBTLearner.

        Args:
            input_dim (int): The number of input features.
            output_dim (int): The number of output dimensions.
            tree_struct (Dict): A dictionary containing tree structure parameters.
            optimizers (Union[Dict, List]): A dictionary or list of dictionaries containing optimizer parameters.
            params (Dict): A dictionary containing model parameters.
            policy_dim (Optional[int]): The dimension of the policy output. Defaults to None -> if None
                assumes to equal output dim.
            verbose (int, optional): Verbosity level. Defaults to 0.
            device (str, optional): The device to run the model on. Defaults to 'cpu'.
            name (str, optional): Name identifier for this learner. Defaults to 'GBRL'.
        """
        super().__init__(input_dim, output_dim, tree_struct, params, policy_dim, verbose, device)
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        validate_optimizer_ranges(optimizers)
        validate_monotonic_optimizer_compat(self.monotonic_constraints, optimizers)
        _check_linear_scheduler_supported(optimizers, tree_struct.get('grow_policy', 'greedy').lower(),
                                          self.device)
        self.optimizers = optimizers
        self.student_model = None
        self._feature_mapping_installed = False
        self.learner_name = name

    def reset(self) -> None:
        """
        Resets the learner to its initial state,
        reinitializing the C++ model and optimizers.

        After distil(), training continues from the current learning rates and
        iteration count. The learner is left unchanged if the rebuild fails.
        """
        continuing = self.student_model is not None
        optimizers = [opt.copy() for opt in self.optimizers]
        if continuing and self._cpp_model is not None:
            for opt, lr in zip(optimizers, self._cpp_model.get_scheduler_lrs()):
                opt['init_lr'] = lr
        validate_monotonic_optimizer_compat(self.monotonic_constraints, optimizers)
        total_iterations = self.total_iterations if continuing else 0

        mono = _monotonic_constraint_arrays(self.monotonic_constraints, self.policy_dim, self.input_dim)
        cpp_model = GBRL_CPP(**self.params, learner_name=self.learner_name,
                             n_mono_constraints=0 if mono is None else len(mono[0]))
        cpp_model.set_feature_weights(self.feature_weights)
        cpp_model.set_lambda_objs(self.lambda_objs)
        if mono is not None:
            cpp_model.set_monotonic_constraints(*mono)
        try:
            for opt in optimizers:
                cpp_model.set_optimizer(**(remaining_schedule(opt, total_iterations) if continuing else opt))
        except RuntimeError as exc:
            raise ValueError(f"Invalid GBRL optimizer configuration: {exc}") from exc

        self._cpp_model = cpp_model
        self.optimizers = optimizers
        self.total_iterations = total_iterations
        self.feature_mapping = None
        self._feature_mapping_installed = False

    def _native_models(self) -> List:
        return [self._cpp_model]

    def _student_models(self) -> List:
        return [] if self.student_model is None else [self.student_model]

    def step(self,
             inputs: NumericalData,
             grads: Union[NumericalData, Tuple[NumericalData, ...]],
             obj_labels: Optional[NumericalData] = None,
             ) -> None:
        """
        Performs a single gradient update step by adding a decision tree to the ensemble.

        Args:
            inputs (NumericalData): Input features (NumPy array or PyTorch tensor).
            grads (NumericalData or Tuple[NumericalData, ...]): Gradients for the update step.
            obj_labels (Optional[NumericalData]): Optional objective label vector.

        Returns:
            None
        """
        assert self._cpp_model is not None, "Model not initialized!"
        assert isinstance(grads, (list, tuple, np.ndarray, th.Tensor)), \
            "Invalid gradients type"
        super().step(inputs)
        self._install_feature_mapping_once(inputs)

        n_samples = (1 if self.input_dim > 1 else len(inputs)) if inputs.ndim == 1 else len(inputs)
        obj_labels, default_obj_idx = prepare_objective_labels(
            obj_labels, n_samples, self.n_objs, getattr(self, 'validate_obj_labels', None))

        if isinstance(grads, tuple):
            grads = concatenate_arrays(grads, axis=-1)

        if inputs.ndim == 1:
            inputs = inputs.reshape((1, self.input_dim) if self.input_dim > 1 else (len(inputs), 1))  # type: ignore

        grads = grads.reshape((self.n_objs, len(inputs), self.output_dim))  # type: ignore
        inputs = self._mapping_input(inputs)
        num_inputs, cat_inputs = preprocess_features(inputs)

        self._memory = []
        self._cpp_model.step(obs=self.transform_data(num_inputs),
                             categorical_obs=cat_inputs,
                             grads=self.transform_data(grads),  # type: ignore
                             obj_labels=self.transform_data(obj_labels),
                             default_obj_idx=default_obj_idx)
        self._memory = []

        self.iteration = self._cpp_model.get_iteration()
        self.total_iterations += 1
        warn_on_projection_limit(self._cpp_model)

    def fit(self, features: NumericalData,
            targets: NumericalData, iterations: int,
            shuffle: bool = True, loss_type: str = 'MultiRMSE') -> float:
        """
        Fits the model to the provided features and targets for a
        given number of iterations.

        Args:
            features (NumericalData): Input features.
            targets (NumericalData): Target values.
            iterations (int): Number of training iterations.
            shuffle (bool, optional): Whether to shuffle the data. Defaults to True.
            loss_type (str, optional): Type of loss function. Defaults to 'MultiRMSE'.

        Returns:
            float: The final loss value.
        """
        if isinstance(features, th.Tensor):
            features = features.detach().cpu().numpy()
        features = self._mapping_input(features)
        num_features, cat_features = preprocess_features(features)
        self._install_feature_mapping_once(features)
        targets = to_numpy(targets)

        output_dim = self.params['output_dim']
        if targets.ndim == 1 and output_dim > 1:
            targets = targets.reshape((1, output_dim))
        else:
            targets = targets.reshape((len(targets), output_dim))

        # Trees added before a failure are kept, so count them either way.
        iters_before = self._cpp_model.get_iteration()
        try:
            loss = self._cpp_model.fit(num_features, cat_features,
                                       targets.astype(numerical_dtype),
                                       iterations, shuffle, loss_type)
        finally:
            self.iteration = self._cpp_model.get_iteration()
            self.total_iterations += self.iteration - iters_before
        warn_on_projection_limit(self._cpp_model)
        return loss

    def save(self, filename: str) -> None:
        """
        Saves the model to a file.

        Args:
            filename (str): The filename to save the model to.
        """
        assert self._cpp_model is not None, "Can't save non-existent model!"
        self._reject_student("save()")
        status = self._cpp_model.save(filename.rstrip('.') + '.gbrl_model')
        assert status == 0, "Failed to save model"

    def export(self, filename: str, modelname: Optional[str] = None,
               export_format: str = 'float', export_type: str = 'full',
               prefix: str = '') -> None:
        """
        Exports the model to a C header file.

        Args:
            filename (str): The filename to export the model to.
            modelname (str, optional): The name of the model in the C code. Defaults to None.
            export_format (str, optional): Format for exported values ('float', 'fxp8', etc.). Defaults to 'float'.
            export_type (str, optional): Export type ('full', 'compact'). Defaults to 'full'.
            prefix (str, optional): Prefix for exported symbols. Defaults to ''.
        """
        assert self._cpp_model is not None, "Can't export non-existent model!"
        self._reject_student("export()")
        status = self._cpp_model.export(filename.rstrip('.') + '.h', modelname or "",
                                        export_format, export_type, prefix)
        assert status == 0, "Failed to export model"

    @classmethod
    def load(cls, filename: str, device: str) -> "GBTLearner":
        """
        Loads a GBTLearner model from a file.

        Args:
            filename (str): The filename to load the model from.
            device (str): The device to load the model onto.

        Returns:
            GBTLearner: The loaded GBTLearner instance.
        """
        filename = filename.rstrip('.')
        if '.gbrl_model' not in filename:
            filename += '.gbrl_model'
        assert os.path.isfile(filename), "filename doesn't exist!"

        cpp_model = GBRL_CPP.load(filename)
        metadata = cpp_model.get_metadata()
        instance = cls.__new__(cls)
        instance._cpp_model = cpp_model
        instance._memory = []
        instance.student_model = None
        instance.learner_name = cpp_model.get_learner_name()
        instance.optimizers = cpp_model.get_optimizers()
        validate_optimizer_ranges(instance.optimizers)
        instance.tree_struct = tree_struct_from_metadata(metadata)
        instance.params = _params_from_metadata(metadata, instance.tree_struct, cpp_model.get_device())
        instance.set_device(device)

        instance.input_dim = metadata['input_dim']
        instance.output_dim = metadata['output_dim']
        instance.policy_dim = metadata['policy_dim']
        instance.n_objs = metadata['n_objs']
        instance.verbose = metadata['verbose']
        instance.iteration = metadata['iteration']
        instance.total_iterations = metadata['iteration']
        instance.validate_obj_labels = None
        saved_lambdas = cpp_model.get_lambda_objs()
        instance.lambda_objs = (np.ones(instance.n_objs, dtype=numerical_dtype) if saved_lambdas is None
                                else np.ascontiguousarray(saved_lambdas, dtype=numerical_dtype))
        instance.feature_weights = cpp_model.get_feature_weights()

        feature_mapping = cpp_model.get_feature_mapping()
        instance._feature_mapping_installed = is_valid_feature_mapping(
            feature_mapping, instance.input_dim,
            int(metadata.get('n_num_features', 0)), int(metadata.get('n_cat_features', 0)))
        instance.feature_mapping = feature_mapping if instance._feature_mapping_installed else None

        instance.monotonic_constraints = _monotonic_constraints_from_cpp(cpp_model, metadata)
        if instance.monotonic_constraints and instance.tree_struct['grow_policy'].lower() != 'oblivious':
            raise ValueError(
                f"Monotonic constraints require oblivious grow_policy, got "
                f"'{instance.tree_struct['grow_policy']}'")
        validate_monotonic_optimizer_compat(instance.monotonic_constraints, instance.optimizers)
        if instance.feature_mapping is not None:
            validate_monotonic_features_numerical(instance.monotonic_constraints, instance.feature_mapping[1])
        return instance

    def get_schedule_learning_rates(self) -> Union[np.ndarray,
                                                   Tuple[np.ndarray, ...]]:
        """
        Returns the learning rates of the schedulers.

        Returns:
            Union[int, Tuple[int, int]]: The learning rates.
        """
        return self._cpp_model.get_scheduler_lrs()

    def get_iteration(self) -> int:
        """
        Returns the current iteration number.

        Returns:
            int: The current iteration number.
        """
        return self._cpp_model.get_iteration()

    def get_num_trees(self) -> int:
        """
        Returns the total number of trees in the ensemble.

        Returns:
            int: The total number of trees.
        """
        num_trees = self._cpp_model.get_num_trees()
        if self.student_model is not None:
            num_trees += self.student_model.get_num_trees()
        return num_trees

    def set_bias(self, bias: Union[NumericalData, float]) -> None:
        """
        Sets the bias of the model.

        Args:
            bias (Union[NumericalData, float]): The bias value.
        """
        try:
            self._cpp_model.set_bias(to_cpp_vector(bias))
        except RuntimeError as e:
            print(f"Caught an exception in GBRL: {e}")

    def set_feature_weights(self, feature_weights: Union[NumericalData, float]) -> None:
        """
        Sets the feature weights of the model.

        Args:
            feature_weights (Union[NumericalData, float]): The feature weights.
        """
        assert self._cpp_model is not None, "Model not initialized!"
        if isinstance(feature_weights, th.Tensor):
            assert (feature_weights >= 0).all(), "feature weights contains non-positive values"
        elif isinstance(feature_weights, np.ndarray):
            assert np.all(feature_weights >= 0), "feature weights contains non-positive values"
        else:
            assert feature_weights >= 0, "feature weights contains non-positive values"

        weights = to_cpp_vector(feature_weights)
        try:
            self._cpp_model.set_feature_weights(weights)
        except RuntimeError as e:
            print(f"Caught an exception in GBRL: {e}")
            return
        self.feature_weights = weights

    def get_bias(self) -> np.ndarray:
        """
        Returns the bias of the model.

        Returns:
            np.ndarray: The bias.
        """
        return self._cpp_model.get_bias()

    def get_feature_weights(self) -> np.ndarray:
        """
        Returns the feature weights of the model.

        Returns:
            np.ndarray: The feature weights.
        """
        return self._cpp_model.get_feature_weights()

    def get_device(self) -> str:
        """
        Returns the device the model is running on.

        Returns:
            str: The device.
        """
        return self._cpp_model.get_device()

    def get_export_data(self) -> Dict[str, Any]:
        """Returns the export data for the ensemble, suitable for inference.

        Extracts a simplified representation of the trained ensemble that
        contains only the data needed for inference: split feature indices,
        split thresholds, optimizer-scaled leaf values, and bias. This is
        the same data that :meth:`export` writes to a C header file, but
        returned as a Python dictionary of NumPy arrays.

        .. note::
            Only numerical oblivious ensembles with SGD optimizers are supported.
            Active splits are packed per tree; training padding is omitted.

        Returns:
            Dict[str, Any]: Dictionary with the following keys:

            - ``n_trees`` (int): Number of trees in the ensemble.
            - ``n_leaves`` (int): Total number of leaves across all trees.
            - ``input_dim`` (int): Number of input features.
            - ``output_dim`` (int): Dimensionality of output predictions.
            - ``max_depth`` (int): Maximum depth of any tree.
            - ``num_features`` (int): Number of numerical features.
            - ``binary_features`` (int): Total binary split nodes (sum of tree depths).
            - ``tree_depths`` (np.ndarray): Active depth per tree ``(n_trees,)``.
            - ``tree_leaf_counts`` (np.ndarray): Leaf count per tree ``(n_trees,)``.
            - ``bias`` (np.ndarray): Model bias, shape ``(output_dim,)``.
            - ``feature_indices`` (np.ndarray): Split feature index per node,
              shape ``(binary_features,)``.
            - ``feature_values`` (np.ndarray): Split threshold per node,
              shape ``(binary_features,)``.
            - ``leaf_values`` (np.ndarray): Optimizer-scaled leaf predictions,
              shape ``(n_leaves, output_dim)``.

        Raises:
            AssertionError: If the C++ model is not initialized.
        """
        assert self._cpp_model is not None, "Model not initialized!"
        self._reject_student("get_export_data()")
        return self._cpp_model.get_export_data()

    def get_tree(self, tree_idx: int) -> Dict[str, Any]:
        """Extract a single tree from the ensemble.

        Returns a dictionary containing all arrays that define the structure
        and predictions of one tree. The dict is suitable for serialization
        (e.g. via MPI, pickle, or JSON) and can be inserted into another
        ensemble using :meth:`add_tree`.

        For **OBLIVIOUS** trees ``split_count=1`` (one shared set of splits).
        For **GREEDY** trees ``split_count=n_leaves`` (per-leaf split paths).

        Parameters:
            tree_idx (int): 0-based index of the tree to extract.

        Returns:
            Dict[str, Any]: Dictionary with scalar metadata and NumPy arrays:

            - ``n_leaves`` (int): Number of leaves in the tree.
            - ``tree_depth`` (int): Depth of the tree.
            - ``output_dim`` (int): Dimensionality of leaf values.
            - ``max_depth`` (int): Ensemble max depth parameter.
            - ``n_objs`` (int): Number of multi-objective objectives.
            - ``split_count`` (int): Number of split-indexed entries.
            - ``is_oblivious`` (bool): Whether the tree uses oblivious grow policy.
            - ``depths`` (np.ndarray): Depth(s), shape ``(1,)`` or ``(n_leaves,)``.
            - ``values`` (np.ndarray): Leaf predictions, shape ``(n_leaves, output_dim)``.
            - ``edge_weights`` (np.ndarray): Edge weights, shape ``(n_leaves, max_depth)``.
            - ``feature_indices`` (np.ndarray): Split feature indices,
              shape ``(split_count, max_depth)``.
            - ``feature_values`` (np.ndarray): Split thresholds,
              shape ``(split_count, max_depth)``.
            - ``is_numerics`` (np.ndarray): Numeric flags,
              shape ``(split_count, max_depth)``.
            - ``inequality_directions`` (np.ndarray): Inequality directions,
              shape ``(n_leaves, max_depth)``.
            - ``categorical_values`` (np.ndarray): Categorical split values (flat char array).
            - ``densities`` (np.ndarray): Multi-objective densities,
              shape ``(n_leaves, n_objs)``.

        Raises:
            AssertionError: If the C++ model is not initialized.
            RuntimeError: If ``tree_idx`` is out of range.
        """
        assert self._cpp_model is not None, "Model not initialized!"
        self._reject_student("get_tree()")
        return self._cpp_model.get_tree(tree_idx)

    def add_tree(self, tree_dict: Dict[str, Any]) -> None:
        """Add a tree to the ensemble from a dictionary.

        Appends the tree described by ``tree_dict`` to the end of the
        ensemble. This is the counterpart to :meth:`get_tree` for
        distributed ensemble synchronization (e.g. MPI broadcast).

        The tree dict must have the same ``output_dim``, ``max_depth``,
        and ``is_oblivious`` as the target ensemble.

        Parameters:
            tree_dict (Dict[str, Any]): Dictionary as returned by
                :meth:`get_tree`.

        Raises:
            AssertionError: If the C++ model is not initialized.
            RuntimeError: If the tree data is incompatible with the ensemble, or
                the ensemble has monotonic constraints.

        .. note::
            Initialize the destination feature layout with ``predict`` on
            representative inputs before inserting trees. Validation runs once
            per insertion on either backend.
        """
        assert self._cpp_model is not None, "Model not initialized!"
        before = self._cpp_model.get_iteration()
        self._cpp_model.add_tree(tree_dict)
        self.iteration = self._cpp_model.get_iteration()
        self.total_iterations += self.iteration - before

    def print_tree(self, tree_idx: int) -> None:
        """
        Prints the tree at the given index.

        Args:
            tree_idx (int): The index of the tree to print.
        """
        self._reject_student("print_tree()")
        self._cpp_model.print_tree(tree_idx)

    def plot_tree(self, tree_idx: int, filename: str) -> None:
        """
        Plots the tree at the given index and saves it to a file.

        Args:
            tree_idx (int): The index of the tree to plot.
            filename (str): The filename to save the plot to.
        """
        self._reject_student("plot_tree()")
        try:
            self._cpp_model.plot_tree(tree_idx, filename.rstrip('.'))
        except RuntimeError as e:
            print(f"Caught an exception in GBRL: {e}")

    def tree_shap(self, tree_idx: int, features:
                  NumericalData, return_base: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Computes SHAP values for a single tree.

        Implementation based on - https://github.com/yupbank/linear_tree_shap
        See Linear TreeShap, Yu et al, 2023, https://arxiv.org/pdf/2209.08192

        For Adam models, tree_shap(tree_idx, x) explains tree tree_idx using the
        Adam optimizer state as it actually was before that tree was applied
        (built up by all preceding trees), not tree tree_idx in isolation.

        Args:
            tree_idx (int): tree index
            features (NumericalData): input data
            return_base (bool): if True, return (phi, base) where base has shape
                (n_samples, output_dim). base[s] + phi[s].sum(axis=0) equals the
                actual contribution of tree tree_idx for sample s. For Adam,
                base is sample-specific.

        Returns:
            np.ndarray or tuple: shap values, or (shap_values, base_values) if
                return_base=True
        """
        args = self._shap_inputs(features, "tree_shap()")
        if return_base:
            return self._cpp_model.tree_shap_and_base(tree_idx, *args)
        return self._cpp_model.tree_shap(tree_idx, *args)

    def shap(self, features: NumericalData, return_base: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Computes SHAP values for the entire ensemble.

        Uses Linear tree shap for each tree in the ensemble (sequentially)
        Implementation based on - https://github.com/yupbank/linear_tree_shap
        See Linear TreeShap, Yu et al, 2023, https://arxiv.org/pdf/2209.08192

        For Adam models, GBRL explains each tree using the Adam optimizer state
        as it actually was before that tree was applied. The numbers always add up:
        base + phi.sum(axis=1) == predict(x). Per-feature scores are approximate
        because GBRL uses the optimizer state from the real path, not from
        hypothetical alternative paths.

        Args:
            features: input data
            return_base: if True, return (phi, base) where base has shape
                (n_samples, output_dim) and satisfies base[s] + phi[s].sum(axis=0) == predict(x_s).
                For Adam, base is sample-specific. For SGD, it is shared across samples by construction.

        Returns:
            np.ndarray or tuple: shap values, or (shap_values, base_values) if
                return_base=True
        """
        args = self._shap_inputs(features, "shap()")
        if return_base:
            return self._cpp_model.ensemble_shap_and_base(*args)
        return self._cpp_model.ensemble_shap(*args)

    def set_device(self, device: Union[str, th.device]) -> None:
        """
        Sets the device the model should run on.

        The main and student models are moved together; if either move fails,
        both are returned to the original device. If CUDA is unavailable the
        backend stays on CPU and a RuntimeWarning is issued.

        Args:
            device (Union[str, th.device]): The device to set.
        """
        self._move_to_device(device)

    def predict(self,
                inputs: NumericalData,
                requires_grad: bool = True,
                start_idx: Optional[int] = None,
                stop_idx: Optional[int] = None,
                tensor: bool = True) -> NumericalData:
        """
        Predicts the output for the given features.

        Args:
            inputs (NumericalData): Input features.
            requires_grad (bool, optional): Whether to compute gradients. Defaults to True.
            start_idx (int, optional): Start index for prediction. Defaults to 0.
            stop_idx (int, optional): Stop index for prediction. Defaults to None.
            tensor (bool, optional): Whether to return a tensor. Defaults to True.

        Returns:
            NumericalData: The predicted output.
        """
        assert self._cpp_model is not None, "No model loaded!"
        has_range = start_idx not in (None, 0) or stop_idx not in (None, 0)
        if self.student_model is not None and has_range:
            raise ValueError(
                "Ranged prediction (start_idx/stop_idx) is not supported when a "
                "student model is attached. The combined tree sequence has no defined "
                "ordering. Call predict() without range arguments.")
        if stop_idx is None:
            stop_idx = 0

        num_inputs, cat_inputs = preprocess_features(self._mapping_input(inputs))

        self._memory = []
        preds = self._cpp_model.predict(obs=self.transform_data(num_inputs),
                                        categorical_obs=cat_inputs,
                                        start_tree_idx=start_idx,
                                        stop_tree_idx=stop_idx)
        self._memory = []
        preds = th.from_dlpack(preds) if not isinstance(preds, np.ndarray) else preds  # type: ignore

        if self.student_model is not None:
            student_preds = self.student_model.predict(obs=self.transform_data(num_inputs),
                                                       categorical_obs=cat_inputs,
                                                       start_tree_idx=start_idx,
                                                       stop_tree_idx=stop_idx)
            if not isinstance(student_preds, np.ndarray):
                student_preds = th.from_dlpack(student_preds)  # type: ignore
            preds += student_preds

        return ensure_leaf_tensor_or_array(preds, tensor, requires_grad, self.device)

    def predict_densities(self,
                          inputs: NumericalData,
                          start_idx: Optional[int] = None,
                          stop_idx: Optional[int] = None,
                          tensor: bool = False) -> NumericalData:
        """
        Predicts the per-objective density distribution for the given features.

        For each sample, the per-objective density vector of every leaf it lands
        in is accumulated and then divided by the number of traversed trees.
        For a nonempty tree range, every output row sums to 1
        and can be read as a distribution over objectives / label classes.
        Empty ensembles and empty ranges return zeros.

        Unlike :meth:`predict`, no bias, learning rate, or optimizer is applied,
        and the student model is not included.

        Args:
            inputs (NumericalData): Input features.
            start_idx (int, optional): Start tree index. Defaults to 0.
            stop_idx (int, optional): Stop tree index. Defaults to None (all trees).
            tensor (bool, optional): Whether to return a tensor. Defaults to False.

        Returns:
            NumericalData: Densities of shape (n_samples, n_objs).
        """
        assert self._cpp_model is not None, "No model loaded!"
        start_idx = 0 if start_idx is None else start_idx
        stop_idx = 0 if stop_idx is None else stop_idx
        n_trees = self._cpp_model.get_num_trees()
        end_idx = n_trees if stop_idx == 0 else stop_idx
        if (not isinstance(start_idx, (int, np.integer)) or
                not isinstance(stop_idx, (int, np.integer)) or
                not 0 <= start_idx <= end_idx <= n_trees):
            raise ValueError("Invalid density prediction tree range")

        num_inputs, cat_inputs = preprocess_features(self._mapping_input(inputs))

        self._memory = []
        densities = self._cpp_model.predict_densities(
            obs=self.transform_data(num_inputs),
            categorical_obs=cat_inputs,
            start_tree_idx=start_idx,
            stop_tree_idx=stop_idx)
        self._memory = []

        if not isinstance(densities, np.ndarray):
            densities = th.from_dlpack(densities)  # type: ignore
        densities = densities.reshape(-1, self.n_objs)
        return ensure_leaf_tensor_or_array(densities, tensor, False, self.device)

    def distil(self,
               obs: np.ndarray,
               targets: np.ndarray,
               params: Dict,
               verbose: int = 0) -> Tuple[float, Dict]:
        """
        Distills the model into a student model.

        The student is attached only if training and the following reset()
        succeed; otherwise the learner is unchanged.

        Args:
            obs (np.ndarray): Input observations.
            targets (np.ndarray): Target values.
            params (Dict): Distillation parameters. Must contain 'min_steps'
                and 'limit_steps'.
            verbose (int, optional): Verbosity level. Defaults to 0.

        Returns:
            Tuple[float, Dict]: The final loss and updated parameters.
        """
        if self.monotonic_constraints:
            raise ValueError(
                "Distillation is not supported for models with monotonic "
                "constraints. predict() adds the student model's output to the "
                "main model's, and the student is not constrained, so the result "
                "would not be guaranteed monotone.")
        for required in ('min_steps', 'limit_steps'):
            if required not in params:
                raise ValueError(
                    f"Distillation requires '{required}' in params, got keys "
                    f"{sorted(params)}")

        obs = self._mapping_input(obs)
        num_obs, cat_obs = preprocess_features(obs)
        student, tr_loss = train_student(obs, num_obs, cat_obs, targets, params,
                                         self.input_dim, self.output_dim, self.policy_dim, self.device,
                                         self.feature_weights, self.params.get('distil_batch_size', 2048),
                                         verbose)

        previous_student = self.student_model
        self.student_model = student
        try:
            self.reset()
        except Exception:
            self.student_model = previous_student
            raise
        return tr_loss, params

    def _reject_unsupported_matrix_representation(self, what: str) -> None:
        """Adam's per-tree contribution depends on each sample's optimizer state,
        so it cannot be written as one value per leaf (A @ V != predict(X)).
        """
        if uses_adam(self.optimizers):
            raise ValueError(
                f"{what} is not supported for models using the Adam optimizer. "
                f"Adam's per-tree contribution is sample-specific, so it cannot "
                f"be represented as one value per leaf. Use SGD.")

    def _reject_constrained_compression(self) -> None:
        """Compression rewrites leaf values without re-applying the monotonic projection."""
        if self.monotonic_constraints:
            raise ValueError(
                "Compression is not supported for models with monotonic "
                "constraints. Compression rewrites leaf values and does not "
                "re-apply the monotonic projection, so the compressed model "
                "would no longer satisfy them.")

    def get_matrix_representation(self, features: NumericalData) -> \
            Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """
        Converts input features into matrix representations required for compression.

        Args:
            features (NumericalData): Input feature batch of shape (n_samples, n_features),
                either as a NumPy array or a PyTorch tensor.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]: A tuple containing:
                - A (np.ndarray): Feature-to-leaf assignment matrix.
                - V (np.ndarray): Leaf value matrix.
                - n_leaves_per_tree (np.ndarray): Number of leaves in each tree.
                - n_leaves (int): Total number of leaves.
                - n_trees (int): Total number of trees.
        """
        self._reject_unsupported_matrix_representation("get_matrix_representation()")
        self._reject_student("get_matrix_representation()")
        if isinstance(features, th.Tensor):
            features = features.detach().cpu().numpy().astype(np.single)
        num_features, cat_features = preprocess_features(self._mapping_input(features))
        if num_features is not None:
            num_features = num_features.astype(np.single)
        return self._cpp_model.get_matrix_representation(num_features, cat_features)

    def compress(self, trees_to_keep: int, gradient_steps: int, features: NumericalData,
                 actions: Optional[th.Tensor] = None, log_std: Optional[th.Tensor] = None,
                 method: str = 'first_k', dist_type: str = 'supervised_learning',
                 optimizer_kwargs: Optional[Dict[str, Any]] = None,
                 least_squares_W: bool = True, temperature: float = 1.0, lambda_reg: float = 1.0, **kwargs) -> float:
        """
        Compresses the tree ensemble by selecting and retraining a subset of trees.

        Args:
            trees_to_keep (int): Number of trees to retain in the compressed model.
            gradient_steps (int): Number of optimization steps during compression.
            features (NumericalData): Input feature matrix (n_samples, n_features).
            actions (th.Tensor, optional): Target actions (for policy compression). Required if dist_type
                is not 'supervised_learning'.
            log_std (th.Tensor, optional): Log standard deviation (only used for certain policy types).
            method (str): Tree selection method. Defaults to 'first_k'.
            dist_type (str): Compression type ('supervised_learning', 'actor', etc.).
            optimizer_kwargs (dict, optional): Optimizer configuration.
            least_squares_W (bool): Whether to use least-squares to estimate weights (for supervised compression).
            temperature (float): Temperature parameter for soft selection.
            lambda_reg (float): L2 regularization coefficient on weights.
            **kwargs: Additional keyword arguments passed to the compressor.

        Returns:
            float: Final loss value after compression.
        """
        assert actions is not None or dist_type == 'supervised_learning', \
            "Cannot compress a policy without actions unless using supervised_learning mode"
        self._reject_constrained_compression()
        self._reject_unsupported_matrix_representation("compress()")
        assert self._cpp_model is not None, "Cannot compress: no model has been trained"
        check_trees_to_keep(trees_to_keep, self._cpp_model.get_num_trees())
        compressor_kwargs = {'gradient_steps': gradient_steps, 'method': method,
                             'optimizer_kwargs': optimizer_kwargs, 'temperature': temperature,
                             'lambda_reg': lambda_reg, **kwargs}
        loss = compress_model(self._cpp_model, self.get_matrix_representation(features), trees_to_keep,
                              self.output_dim, self.device, actions, log_std, dist_type,
                              least_squares_W, compressor_kwargs)
        if self.verbose > 0:
            print(f"Finished compressing - compressed model has {self.get_num_trees()} trees")
        return loss

    def print_ensemble_metadata(self):
        """Prints the metadata of the ensemble."""
        if self._cpp_model is None:
            print("No model loaded!")
            return
        self._cpp_model.print_ensemble_metadata()

    def __copy__(self):
        """Copy Python state and native ensembles independently."""
        result = type(self).__new__(type(self))
        excluded = {'_cpp_model', 'student_model', '_memory'}
        result.__dict__ = deepcopy({k: v for k, v in self.__dict__.items() if k not in excluded})
        result._memory = []
        result._cpp_model = GBRL_CPP(self._cpp_model) if self._cpp_model is not None else None
        result.student_model = GBRL_CPP(self.student_model) if self.student_model is not None else None
        return result
