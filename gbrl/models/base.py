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
Base Model Module

This module provides the abstract base class for all GBRL models,
defining the common interface for gradient boosting tree models.
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Union

import numpy as np
import torch as th

from gbrl.common.utils import NumericalData
from gbrl.learners.gbt_learner import GBTLearner


def step_inputs(observations: Optional[NumericalData], stored: Optional[NumericalData],
                input_dim: int) -> Tuple[NumericalData, int]:
    """Return the inputs to train on (stored forward-pass input if None) and their sample count.

    A 1-D input is one sample, unless the model has a single feature.
    """
    if observations is None:
        assert stored is not None, ("Cannot update trees without input. "
                                    "Make sure model is called with requires_grad=True")
        observations = stored
    if observations.ndim == 1:
        return observations, 1 if input_dim > 1 else len(observations)
    return observations, len(observations)


def stored_grad(params, n_samples: int, index: Optional[int] = None) -> th.Tensor:
    """Gradient of the stored forward-pass output (params, or params[index]), scaled by n_samples."""
    assert params is not None, "params must be set to compute gradients."
    if index is not None:
        assert isinstance(params, tuple), "params must be a tuple to compute gradients."
        params = params[index]
    assert isinstance(params, th.Tensor), "params must be a Tensor to compute gradients."
    assert params.grad is not None, "params.grad must be set to compute gradients."
    return params.grad.detach() * n_samples


class BaseGBT(ABC):
    """
    Abstract base class for gradient boosting tree models.

    This class defines the fundamental interface for all GBRL models and manages
    common functionality such as parameter storage, gradient tracking, and
    model serialization.

    Attributes:
        learner: The underlying GBTLearner instance.
        grads: Stored gradients from the last backward pass.
        params: Stored parameters (predictions) from the last forward pass.
        input: Stored input from the last forward pass (when requires_grad=True).
    """
    def __init__(self):
        """
        Initializes the BaseGBT model.

        Sets up internal state for gradient tracking and parameter storage.
        """
        self.learner = None
        self.grads: Optional[Union[NumericalData, Tuple[Optional[NumericalData], ...]]] = None
        self.params: Optional[Union[NumericalData, Tuple[Optional[NumericalData], ...]]] = None
        self.input = None
        self.inputs = None

    def set_bias(self, *args, **kwargs) -> None:
        """
        Sets the bias term for the GBRL model.

        This method should be implemented by subclasses to set the initial
        bias value for predictions.

        Raises:
            NotImplementedError: This is an abstract method that must be
                implemented by subclasses.
        """
        assert self.learner is not None, "learner must be initialized first"
        self.learner.set_bias(*args, **kwargs)

    def set_feature_weights(self, feature_weights: NumericalData) -> None:
        """
        Sets per-feature importance weights for split selection.

        Feature weights are used to scale the contribution of each feature
        when selecting the best split during tree construction. Higher weights
        give features more importance in the splitting process.

        Args:
            feature_weights (NumericalData): Array of weights (one per feature).
                All weights must be >= 0.

        Raises:
            AssertionError: If learner is not initialized or weights are invalid.
        """
        assert self.learner is not None, "learner must be initialized first"

        if isinstance(feature_weights, th.Tensor):
            feature_weights = feature_weights.clone().detach().cpu().numpy()
        # GBRL works with 2D numpy arrays.
        if len(feature_weights.shape) == 1:
            feature_weights = feature_weights[:, np.newaxis]
        self.learner.set_feature_weights(feature_weights.astype(np.single))

    def get_iteration(self) -> Union[int, Tuple[int, ...]]:
        """
        Gets the current number of boosting iterations completed.

        Returns:
            Union[int, Tuple[int, ...]]: Number of boosting iterations per learner.
                Returns a single int for single models or a tuple for multi-models.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.get_iteration()

    def get_total_iterations(self) -> int:
        """
        Gets the total cumulative number of boosting iterations.

        For actor-critic models with separate learners, this returns the sum
        of iterations across both actor and critic. For single models or shared
        architectures, this equals get_iteration().

        Returns:
            int: Total number of boosting iterations across all learners.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.get_total_iterations()

    def get_schedule_learning_rates(self) -> Union[float, Tuple[float, ...]]:
        """
        Gets current scheduled learning rate values for all optimizers.

        For constant schedules, returns the initial learning rate unchanged.
        For linear schedules, returns the learning rate adjusted based on the
        number of trees in the ensemble relative to the total expected iterations.

        Returns:
            Union[float, Tuple[float, ...]]: Current learning rate(s) per optimizer.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.get_schedule_learning_rates()

    @abstractmethod
    def step(self, *args, **kwargs) -> None:
        """
        Performs a single boosting step by fitting one tree to gradients.

        This method should be implemented by subclasses to add a new tree to
        the ensemble based on the computed gradients.

        Raises:
            NotImplementedError: This is an abstract method that must be
                implemented by subclasses.
        """
        pass

    def fit(self, *args, **kwargs) -> Union[float, Tuple[float, ...]]:
        """
        Fits the model for multiple iterations (supervised learning mode).

        This method performs batch training by fitting multiple trees
        sequentially on the provided data.

        Returns:
            Union[float, Tuple[float, ...]]: Final loss value(s) per learner
                averaged over all examples.

        Raises:
            NotImplementedError: This method must be implemented by subclasses
                that support supervised learning.
        """
        raise NotImplementedError

    def get_num_trees(self, *args, **kwargs) -> Union[int, Tuple[int, ...]]:
        """
        Gets the total number of trees in the ensemble.

        Returns:
            Union[int, Tuple[int, ...]]: Number of trees in the ensemble per learner.
                Returns a single int for single models or a tuple for multi-models.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.get_num_trees(*args, **kwargs)

    def tree_shap(self, tree_idx: int, features: NumericalData, *args, **kwargs) -> \
            Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Calculates SHAP values for a single tree in the ensemble.

        Implementation based on Linear TreeShap algorithm by Yu et al., 2023.
        See: https://arxiv.org/pdf/2209.08192 and
        https://github.com/yupbank/linear_tree_shap

        Args:
            tree_idx (int): Index of the tree to compute SHAP values for.
            features (NumericalData): Input features for SHAP computation.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]: SHAP values with
                shape [n_samples, n_features, n_outputs]. Returns a tuple of SHAP
                values for separate actor-critic models.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.tree_shap(tree_idx, features, *args, **kwargs)

    def shap(self, features: NumericalData, *args, **kwargs) -> \
            Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Calculates SHAP values for the entire ensemble.

        Implementation based on Linear TreeShap algorithm by Yu et al., 2023.
        Computes SHAP values sequentially for each tree and aggregates them.
        See: https://arxiv.org/pdf/2209.08192 and
        https://github.com/yupbank/linear_tree_shap

        Args:
            features (NumericalData): Input features for SHAP computation.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]: SHAP values with
                shape [n_samples, n_features, n_outputs]. Returns a tuple of SHAP
                values for separate actor-critic models.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.shap(features, *args, **kwargs)

    def save_learner(self, save_path: str) -> None:
        """
        Saves the model to disk.

        Args:
            save_path (str): Absolute path and filename for saving the model.
                The .gbrl_model extension will be added automatically.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        self.learner.save(save_path)

    def export_learner(self, filename: str, modelname: Optional[str] = None,
                       export_format: str = 'float', export_type: str = 'full',
                       prefix: str = '') -> None:
        """
        Exports the model as a C header file for embedded deployment.

        Args:
            filename (str): Absolute path and filename for the exported header.
                The .h extension will be added automatically.
            modelname (Optional[str], optional): Name to use for the model in
                the C code. Defaults to None (empty string).
            export_format (str, optional): Format for exported values
                ('float', 'fxp8', etc.). Defaults to 'float'.
            export_type (str, optional): Export type ('full', 'compact').
                Defaults to 'full'.
            prefix (str, optional): Prefix for exported symbols. Defaults to ''.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        self.learner.export(filename, modelname, export_format, export_type, prefix)

    def get_export_data(self) -> Union[dict, Tuple[dict, ...]]:
        """Returns the export data for the ensemble, suitable for inference.

        Extracts a simplified representation of the trained ensemble that
        contains only the data needed for inference: split feature indices,
        split thresholds, optimizer-scaled leaf values, and bias. This is
        the same data that :meth:`export_learner` writes to a C header file,
        but returned as a Python dictionary of NumPy arrays.

        .. note::
            Only numerical oblivious ensembles with SGD optimizers are supported.
            Active splits are packed per tree; training padding is omitted.

        Returns:
            Union[dict, Tuple[dict, ...]]: Dictionary (or tuple of dicts for
            multi-learner models) with keys:

            - ``n_trees`` (int): Number of trees.
            - ``n_leaves`` (int): Total leaves across all trees.
            - ``input_dim`` (int): Number of input features.
            - ``output_dim`` (int): Output dimensionality.
            - ``max_depth`` (int): Maximum tree depth.
            - ``num_features`` (int): Number of numerical features.
            - ``binary_features`` (int): Total binary split nodes.
            - ``tree_depths`` (np.ndarray): Active depth per tree ``(n_trees,)``.
            - ``tree_leaf_counts`` (np.ndarray): Leaf count per tree ``(n_trees,)``.
            - ``bias`` (np.ndarray): Model bias ``(output_dim,)``.
            - ``feature_indices`` (np.ndarray): Split feature per node ``(binary_features,)``.
            - ``feature_values`` (np.ndarray): Split threshold per node ``(binary_features,)``.
            - ``leaf_values`` (np.ndarray): Scaled leaf values ``(n_leaves, output_dim)``.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.get_export_data()

    def get_tree(self, tree_idx: int) -> Union[dict, Tuple[dict, ...]]:
        """Extract a single tree from the ensemble.

        Returns a dictionary containing all arrays that define the structure
        and predictions of one tree. The dict is suitable for serialization
        (e.g. via MPI, pickle) and can be inserted into another ensemble
        using :meth:`add_tree`.

        Parameters:
            tree_idx (int): 0-based index of the tree to extract.

        Returns:
            Union[dict, Tuple[dict, ...]]: Tree data dictionary. See
            :meth:`~gbrl.learners.gbt_learner.GBTLearner.get_tree`
            for the dictionary schema.

        Raises:
            AssertionError: If learner is not initialized.
            RuntimeError: If ``tree_idx`` is out of range.
        """
        assert self.learner is not None, "learner must be initialized first"
        return self.learner.get_tree(tree_idx)

    def add_tree(self, tree_dict: Union[dict, Tuple[dict, ...]]) -> None:
        """Add a tree to the ensemble from a dictionary.

        Appends the tree described by ``tree_dict`` to the end of the
        ensemble. This is the counterpart to :meth:`get_tree` for
        distributed ensemble synchronization (e.g. MPI broadcast).

        Parameters:
            tree_dict (Union[dict, Tuple[dict, ...]]): Dictionary as returned
                by :meth:`get_tree`. Must be compatible with the ensemble
                (same ``output_dim``, ``max_depth``, and grow policy).

        Raises:
            AssertionError: If learner is not initialized.
            RuntimeError: If the tree data is incompatible or contains invalid
                depths, active feature indices, leaf counts, densities or
                duplicate greedy leaf paths, or if the ensemble has monotonic
                constraints.

        .. note::
            Initialize the destination feature layout with a prediction on
            representative inputs before inserting trees. Imported trees are
            validated once before insertion on either backend. These checks
            add no work to training steps or prediction.
        """
        assert self.learner is not None, "learner must be initialized first"
        self.learner.add_tree(tree_dict)

    def compress(self, trees_to_keep: int, gradient_steps: int, features: NumericalData,
                 actions: Optional[th.Tensor] = None, log_std: Optional[th.Tensor] = None,
                 method: str = 'first_k', dist_type: str = 'supervised_learning',
                 optimizer_kwargs: Optional[dict] = None,
                 least_squares_W: bool = True, temperature: float = 1.0,
                 lambda_reg: float = 1.0, **kwargs) -> Union[float, List[float]]:
        """
        Compresses the tree ensemble by selecting and retraining a subset of trees.

        Args:
            trees_to_keep (int): Number of trees to retain in the compressed model.
            gradient_steps (int): Number of optimization steps during compression.
            features (NumericalData): Input feature matrix (n_samples, n_features).
            actions (th.Tensor, optional): Target actions (for policy compression).
                Required if dist_type is not 'supervised_learning'.
            log_std (th.Tensor, optional): Log standard deviation (only used for
                certain policy types).
            method (str): Tree selection method. Defaults to 'first_k'.
            dist_type (str): Compression type ('supervised_learning', 'actor', etc.).
            optimizer_kwargs (dict, optional): Optimizer configuration.
            least_squares_W (bool): Whether to use least-squares to estimate weights
                (for supervised compression).
            temperature (float): Temperature parameter for soft selection.
            lambda_reg (float): L2 regularization coefficient on weights.
            **kwargs: Additional keyword arguments passed to the compressor.

        Returns:
            Union[float, List[float]]: Final loss after compression; one loss
                per sub-model for multi-learner models.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.compress(
            trees_to_keep=trees_to_keep,
            gradient_steps=gradient_steps,
            features=features,
            actions=actions,
            log_std=log_std,
            method=method,
            dist_type=dist_type,
            optimizer_kwargs=optimizer_kwargs,
            least_squares_W=least_squares_W,
            temperature=temperature,
            lambda_reg=lambda_reg,
            **kwargs
        )

    @classmethod
    def load_learner(cls, load_name: str, device: str) -> "BaseGBT":
        """
        Loads a model from disk.

        Args:
            load_name (str): Full path to the saved model file.
            device (str): Device to load the model onto ('cpu' or 'cuda').

        Returns:
            BaseGBT: Loaded model instance of the appropriate subclass.
        """
        instance = cls.__new__(cls)
        instance.learner = GBTLearner.load(load_name, device)
        instance.grads = None
        instance.params = None
        instance.input = None
        return instance

    def get_params(self) -> Optional[Union[Optional[NumericalData], Tuple[Optional[NumericalData], ...]]]:
        """
        Gets a copy of the model's predicted parameters from the last forward pass.

        Returns:
            Optional[Union[Optional[NumericalData], Tuple[Optional[NumericalData], ...]]]: Cloned/copied
                parameters or None if no forward pass has been performed.
        """
        if self.params is None:
            return None

        if isinstance(self.params, tuple):
            return tuple(
                p.detach().clone() if isinstance(p, th.Tensor) else (p.copy() if p is not None else None)
                for p in self.params
            )

        return self.params.detach().clone() if isinstance(self.params, th.Tensor) else self.params.copy()

    def extract_grads(self) -> Optional[Union[Optional[th.Tensor], Tuple[Optional[th.Tensor], ...]]]:
        """
        Return detached copies of parameter gradients from the last forward pass.

        Returns:
            Optional[Union[th.Tensor, Tuple[Optional[th.Tensor], ...]]]:
                Cloned and detached gradients, or None if no parameters exist or gradients are missing.

        Raises:
            AssertionError: If `self.params` is not a torch.Tensor or a tuple of torch.Tensors.
        """
        if self.params is None:
            return None

        if isinstance(self.params, tuple):
            assert all((p is None or isinstance(p, th.Tensor)) for p in self.params), \
                "All elements of params tuple must be torch.Tensor or None."
            return tuple(
                p.grad.clone().detach() if (p is not None and p.grad is not None) else None  # type: ignore
                for p in self.params
            )

        assert isinstance(self.params, th.Tensor), "params must be a torch.Tensor or tuple of torch.Tensors."
        if self.params.grad is None:
            return None

        return self.params.grad.clone().detach()

    def get_grads(self) -> Optional[Union[NumericalData, Tuple[NumericalData, ...]]]:
        """
        Gets a copy of the gradients from the last backward pass.

        Returns:
            Optional[Union[NumericalData, Tuple[NumericalData, ...]]]: Cloned/copied
                gradients or None if no backward pass has been performed.
        """
        if self.grads is None:
            return None

        if isinstance(self.grads, tuple):
            grads = []
            for g in self.grads:
                if g is not None:
                    grads.append(g.detach().clone() if isinstance(g, th.Tensor) else g.copy())
                else:
                    grads.append(None)
            return tuple(grads)

        return self.grads.detach().clone() if isinstance(self.grads, th.Tensor) else self.grads.copy()

    def set_device(self, device: str):
        """
        Sets the computation device for the GBRL model.

        Args:
            device (str): Target device: 'cpu', 'cuda', or the alias 'gpu'.

        Raises:
            ValueError: If the device name is unknown, or CUDA is requested but
                no usable CUDA device exists.
            AssertionError: If the learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"
        self.learner.set_device(device)

    def get_device(self) -> Union[str, Tuple[str, ...]]:
        """
        Gets the current computation device(s) for the model.

        Returns:
            Union[str, Tuple[str, ...]]: Device string ('cpu' or 'cuda') per learner.
                Returns a single string for single models or a tuple for multi-models.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        return self.learner.get_device()

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Union[NumericalData, Tuple[NumericalData, ...]]:
        """
        Performs forward pass through the model.

        This method should be implemented by subclasses to compute predictions
        and optionally store parameters for gradient computation.

        Returns:
            Union[NumericalData, Tuple[NumericalData, ...]]: Model predictions
                (Tensor or numpy array) per learner.

        Raises:
            NotImplementedError: This is an abstract method that must be
                implemented by subclasses.
        """
        pass

    def print_tree(self, tree_idx: int, *args, **kwargs) -> None:
        """
        Prints detailed information about a specific tree to stdout.

        Args:
            tree_idx (int): Index of the tree to print.

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        self.learner.print_tree(tree_idx, *args, **kwargs)

    def plot_tree(self, tree_idx: int, filename: str, *args, **kwargs) -> None:
        """
        Visualizes a tree and saves it as a PNG image.

        Note: Only works if GBRL was compiled with Graphviz support.

        Args:
            tree_idx (int): Index of the tree to visualize.
            filename (str): Output filename for the PNG image (extension optional).

        Raises:
            AssertionError: If learner is not initialized.
        """
        assert self.learner is not None, "learner must be initialized first"

        self.learner.plot_tree(tree_idx, filename, *args, **kwargs)

    def copy(self) -> "BaseGBT":
        """
        Creates a deep copy of the model instance.

        Returns:
            BaseGBT: A new instance with copied parameters and state.
        """
        return self.__copy__()

    @abstractmethod
    def __copy__(self) -> "BaseGBT":
        """
        Copy constructor implementation.

        This method should be implemented by subclasses to create a proper
        deep copy of the model.

        Returns:
            BaseGBT: A new instance with copied parameters and state.

        Raises:
            NotImplementedError: This is an abstract method that must be
                implemented by subclasses.
        """
        pass
