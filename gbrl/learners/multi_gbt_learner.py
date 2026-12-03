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
Multi-Gradient Boosted Tree Learner Module

This module provides the MultiGBTLearner class for managing multiple
independent gradient boosted tree models. It's used in actor-critic
architectures with separate models.
"""
import json
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch as th

from gbrl import GBRL_CPP
from gbrl.common.utils import (NumericalData, ensure_leaf_tensor_or_array, get_tensor_info,
                               is_valid_feature_mapping, numerical_dtype, prepare_objective_labels,
                               preprocess_features, to_cpp_vector, to_numpy, validate_optimizer_ranges)
from gbrl.learners.base import BaseLearner
from gbrl.learners.common import (check_trees_to_keep, compress_model, remaining_schedule,
                                  train_student, tree_struct_from_metadata, uses_adam)


def _per_learner_optimizers(optimizers: Union[Dict, List[Dict]], n_learners: int) -> List[Dict]:
    """One optimizer copy per learner from a dict, a 1-element list or an n_learners list."""
    if isinstance(optimizers, dict):
        optimizers = [optimizers]
    if len(optimizers) == 1:
        return [optimizers[0].copy() for _ in range(n_learners)]
    if len(optimizers) != n_learners:
        raise ValueError(
            f"optimizers must be a dict or a list of 1 or {n_learners} dicts, got {len(optimizers)}")
    return [opt.copy() for opt in optimizers]


def _learner_names(names: Optional[Union[str, List[str]]], n_learners: int) -> List[str]:
    if names is None:
        return [f"GBRL_{i}" for i in range(n_learners)]
    if isinstance(names, str):
        return [f"{names}_{i}" for i in range(n_learners)]
    assert len(names) == n_learners, f"Number of names ({len(names)}) must match n_learners ({n_learners})"
    return list(names)


def _model_file(filename: str, i: int, custom_names: Optional[List]) -> str:
    return f"{filename}_{i if custom_names is None else custom_names[i]}.gbrl_model"


class MultiGBTLearner(BaseLearner):
    """
    MultiGBTLearner is a gradient boosted tree learner that
    utilizes a C++ backend for efficient computation that contains
    multiple GBT models.
    It supports training, prediction, saving, loading,
    and SHAP value computation.
    """
    def __init__(self, input_dim: int,
                 output_dim: Union[int, List[int]],
                 tree_struct: Dict,
                 optimizers: Union[Dict, List[Dict]],
                 params: Dict,
                 n_learners: int,
                 policy_dim: Optional[Union[int, List[int]]] = None,
                 verbose: int = 0,
                 device: str = 'cpu',
                 names: Optional[Union[str, List[str]]] = None):
        """
        Initializes the MultiGBTLearner.

        Args:
            input_dim (int): The number of input features. Note that all learners share the same input dimension.
            output_dim (int): The number of output dimensions.
            tree_struct (Dict): A dictionary containing tree structure parameters.
            optimizers (Union[Dict, List]): A dictionary or list of
            dictionaries containing optimizer parameters.
            params (Dict): A dictionary containing model parameters.
            n_learners (int): Number of GBT learners.
            policy_dim (Optional[Union[int, List[int]]]): The dimension of the policy space.
            verbose (int, optional): Verbosity level. Defaults to 0.
            device (str, optional): The device to run the model on. Defaults to 'cpu'.
            names (Optional[Union[str, List[str]]], optional): Name(s) for the learner(s). Defaults to None.
        """
        optimizers = _per_learner_optimizers(optimizers, n_learners)
        if isinstance(output_dim, int):
            output_dim = [output_dim] * n_learners
        assert len(output_dim) == n_learners
        if policy_dim is None:
            policy_dim = output_dim
        if isinstance(policy_dim, int):
            policy_dim = [policy_dim] * n_learners

        super().__init__(input_dim=input_dim,
                         output_dim=output_dim,
                         tree_struct=tree_struct,
                         params=params,
                         policy_dim=policy_dim,
                         verbose=verbose,
                         device=device)
        if self.monotonic_constraints:
            raise ValueError(
                "Monotonic constraints are not supported by MultiGBTLearner. "
                "Use GBTLearner, which installs them on its C++ model.")
        self.optimizers = optimizers
        self._cpp_models = None
        self.student_models = None
        self._feature_mapping_installed = False
        # Scheduler steps per learner across resets; reset() replaces the C++
        # models and with them their iteration counts.
        self._consumed_steps = [0] * n_learners
        self.n_learners = n_learners
        self.n_objs_per_model = [self.n_objs] * n_learners
        self.learner_names = _learner_names(names, n_learners)

    def reset(self) -> None:
        """Resets the learner to its initial state, reinitializing the C++ models and optimizers.

        After distil(), training continues from the current learning rates and
        scheduler steps. The learner is left unchanged if the rebuild fails.
        """
        continuing = self.student_models is not None
        optimizers = [opt.copy() for opt in self.optimizers]
        consumed_steps = list(self._consumed_steps)
        if continuing and self._cpp_models:
            for i, model in enumerate(self._cpp_models):
                lrs = model.get_scheduler_lrs()
                if len(lrs) != 1:
                    raise RuntimeError(f"Expected exactly one optimizer for learner {i}, got {len(lrs)}")
                optimizers[i]['init_lr'] = float(lrs[0])
                consumed_steps[i] += model.get_iteration()
        if not continuing:
            consumed_steps = [0] * self.n_learners

        models = []
        for i in range(self.n_learners):
            optimizer = (remaining_schedule(optimizers[i], consumed_steps[i], f" for learner {i}")
                         if continuing else optimizers[i])
            models.append(self._build_model(i, optimizer))

        self._cpp_models = models
        self.optimizers = optimizers
        self._consumed_steps = consumed_steps
        self.total_iterations = self.total_iterations if continuing else 0
        self._feature_mapping_installed = False
        self.feature_mapping = None
        self.iteration = [0] * self.n_learners

    def _build_model(self, i: int, optimizer: Dict):
        """A fresh C++ model for learner i."""
        params = {**self.params, 'input_dim': self.input_dim, 'output_dim': self.output_dim[i],
                  'policy_dim': self.policy_dim[i], 'n_objs': self.n_objs_per_model[i]}
        model = GBRL_CPP(**params, learner_name=self.learner_names[i])
        model.set_feature_weights(self.feature_weights)
        # Learners without policy outputs (critics) weight every objective equally.
        model.set_lambda_objs(self.lambda_objs[:params['n_objs']] if params['policy_dim'] > 0
                              else np.ones(params['n_objs'], dtype=numerical_dtype))
        try:
            model.set_optimizer(**optimizer)
        except RuntimeError as exc:
            raise ValueError(f"Invalid GBRL optimizer configuration for learner {i}: {exc}") from exc
        return model

    def _native_models(self) -> List:
        return list(self._cpp_models)

    def _student_models(self) -> List:
        return [m for m in self.student_models or [] if m is not None]

    def step(self,
             inputs: NumericalData,
             grads: Union[Sequence[NumericalData], NumericalData],
             model_idx: Optional[int] = None,
             obj_labels: Optional[NumericalData] = None,
             obj_idx: Optional[int] = None
             ) -> None:
        """
        Performs a single gradient update step (e.g, adding a single decision tree).

        Args:
            inputs (Union[np.ndarray, th.Tensor, Tuple]): Input features.
            grads (Union[Sequence[NumericalData], NumericalData]): Gradients.
            obj_labels (Optional[NumericalData]): objective label vector.
            model_idx (int, optional): The index of the model.
            obj_idx (int, optional): The index of the objective label.
        """
        assert self._cpp_models is not None, "Model not initialized."
        if model_idx is None:
            assert isinstance(grads, (list, tuple)) and len(grads) == self.n_learners, \
                "When model_idx is not specified, grads must be a list or tuple with length equal to n_learners"
        else:
            assert not isinstance(grads, list), "When model_idx is specified, grads should not be a list"

        super().step(inputs)
        self._install_feature_mapping_once(inputs)

        n_samples = (1 if self.input_dim > 1 else len(inputs)) if inputs.ndim == 1 else len(inputs)
        labelled_idx = model_idx if model_idx is not None else (obj_idx if obj_idx is not None else 0)
        obj_labels, default_obj_idx = prepare_objective_labels(
            obj_labels, n_samples, self.n_objs_per_model[labelled_idx], self.validate_obj_labels)

        if inputs.ndim == 1:
            inputs = inputs.reshape(n_samples, self.input_dim)
        num_inputs, cat_inputs = preprocess_features(self._mapping_input(inputs))

        if model_idx is not None:
            updates = [(model_idx, grads)]
        else:
            updates = list(enumerate(grads))
        for i, model_grads in updates:
            # Objective labels only apply to the learner that owns them.
            labels = obj_labels if i == labelled_idx else None
            model_grads = model_grads.reshape((self.n_objs_per_model[i], n_samples, self.output_dim[i]))
            self._memory = []
            self._cpp_models[i].step(obs=self.transform_data(num_inputs),
                                     categorical_obs=cat_inputs,
                                     grads=self.transform_data(model_grads),  # type: ignore
                                     obj_labels=self.transform_data(labels),
                                     default_obj_idx=default_obj_idx if i == labelled_idx else 0)
            self._memory = []
            self.iteration[i] = self._cpp_models[i].get_iteration()
        self.total_iterations += 1

    def fit(self, inputs: NumericalData,
            targets: Union[List[NumericalData], NumericalData],
            iterations: int, shuffle: bool = True, loss_type: str = 'MultiRMSE',
            model_idx: Optional[int] = None) -> Union[float, List[float]]:
        """
        Fits the model to the provided inputs and targets for a
        given number of iterations.

        Args:
            inputs (NumericalData): Input features.
            targets (Union[List[NumericalData], NumericalData]): Target values.
            iterations (int): Number of training iterations.
            shuffle (bool, optional): Whether to shuffle the data. Defaults to True.
            loss_type (str, optional): Type of loss function. Defaults to 'MultiRMSE'.
            model_idx (int, optional): The index of the model.

        Returns:
            Union[float, List[float]]: The final loss value.
        """
        assert self._cpp_models is not None, "Model not initialized."
        if model_idx is None:
            assert isinstance(targets, (list, tuple)) and len(targets) == self.n_learners, \
                "when model_idx is not specified, targets should be a list with length equal to n_learners"
        else:
            assert not isinstance(targets, (list, tuple)), \
                "when model_idx is specified, targets should not be a list or tuple"
        if isinstance(inputs, th.Tensor):
            inputs = inputs.detach().cpu().numpy()
        inputs = self._mapping_input(inputs)
        num_inputs, cat_inputs = preprocess_features(inputs)
        self._install_feature_mapping_once(inputs)

        indices = range(self.n_learners) if model_idx is None else [model_idx]
        targets = targets if model_idx is None else {model_idx: targets}
        # total_iterations follows learner 0 (or model_idx). Trees added before a
        # failure are kept, so count them either way.
        counted = indices[0]
        iters_before = self._cpp_models[counted].get_iteration()
        losses = []
        try:
            for i in indices:
                target = to_numpy(targets[i])
                target = target.reshape((len(target), self.output_dim[i])).astype(numerical_dtype)
                losses.append(self._cpp_models[i].fit(num_inputs, cat_inputs, target,
                                                      iterations, shuffle, loss_type))
        finally:
            for i in indices:
                self.iteration[i] = self._cpp_models[i].get_iteration()
            self.total_iterations += self.iteration[counted] - iters_before
        return losses if model_idx is None else losses[0]

    def save(self, filename: str, custom_names: Optional[List] = None) -> None:
        """
        Saves the models to a file.

        Args:
            filename (str): The filename to save the model to.
        """
        assert self._cpp_models is not None, "Model not initialized."
        self._reject_student("save()")
        assert custom_names is None or len(custom_names) == self.n_learners, "Custom names must be per learner"
        filename = filename.rstrip('.')
        for i, model in enumerate(self._cpp_models):
            status = model.save(_model_file(filename, i, custom_names))
            assert status == 0, "Failed to save model"

        meta_filename = filename + ".gbrl_meta"
        with open(meta_filename, "w") as meta_file:
            json.dump({'n_learners': self.n_learners, 'custom_names': custom_names,
                       'total_iterations': self.total_iterations}, meta_file, indent=4)
        print(f"Saved {self.n_learners} models with metadata to {meta_filename}")

    def export(self, filename: str, modelname: Optional[str] = None,
               export_format: str = 'float', export_type: str = 'full',
               prefix: str = '') -> None:
        """
        Exports each model to a C header file, <filename>_<i>.h.

        Args:
            filename (str): The filename to export the model to.
            modelname (str, optional): The name of the model in the C code.
            Defaults to None.
            export_format (str, optional): Format for exported values ('float', 'fxp8', etc.). Defaults to 'float'.
            export_type (str, optional): Export type ('full', 'compact'). Defaults to 'full'.
            prefix (str, optional): Prefix for exported symbols. Defaults to ''.
        """
        assert self._cpp_models is not None, "Model not initialized."
        self._reject_student("export()")
        filename = filename.rstrip('.')
        for i, model in enumerate(self._cpp_models):
            status = model.export(f"{filename}_{i}.h", modelname or "", export_format, export_type, prefix)
            assert status == 0, "Failed to export model"

    @classmethod
    def load(cls, filename: str, device: str) -> "MultiGBTLearner":
        """
        Loads a MultiGBTLearner model from files.

        Args:
            filename (str): The filename to load the model from.
            device (str): The device to load the model onto.

        Returns:
            MultiGBTLearner: The loaded MultiGBTLearner instance.
        """
        filename = filename.rstrip('.')
        meta_filename = filename + ".gbrl_meta"
        assert os.path.exists(meta_filename), f"Metadata file {meta_filename} not found!"
        with open(meta_filename, "r") as meta_file:
            file_metadata = json.load(meta_file)
        n_learners = file_metadata['n_learners']
        custom_names = file_metadata['custom_names']
        assert custom_names is None or len(custom_names) == n_learners, "Custom names must be per learner"

        cpp_models = [GBRL_CPP.load(_model_file(filename, i, custom_names)) for i in range(n_learners)]
        optimizers = []
        for i, model in enumerate(cpp_models):
            model_optimizers = model.get_optimizers()
            if len(model_optimizers) != 1:
                raise ValueError(
                    f"Sub-model {i} has {len(model_optimizers)} optimizers; "
                    f"MultiGBTLearner supports exactly one per sub-model.")
            validate_optimizer_ranges(model_optimizers)
            optimizers.extend(model_optimizers)
        model_metadata = [model.get_metadata() for model in cpp_models]
        metadata = model_metadata[0]

        instance = cls.__new__(cls)
        instance.n_learners = n_learners
        instance._cpp_models = cpp_models
        instance._cpp_model = None
        instance.student_models = None
        instance._memory = []
        instance.learner_names = [model.get_learner_name() for model in cpp_models]
        instance.optimizers = optimizers
        instance.input_dim = metadata['input_dim']
        instance.output_dim = [m['output_dim'] for m in model_metadata]
        instance.policy_dim = [m['policy_dim'] for m in model_metadata]
        instance.n_objs = metadata['n_objs']
        instance.n_objs_per_model = [m['n_objs'] for m in model_metadata]
        instance.verbose = metadata['verbose']
        instance.validate_obj_labels = None
        instance.tree_struct = tree_struct_from_metadata(metadata)
        instance.params = {'input_dim': metadata['input_dim'],
                           'output_dim': instance.output_dim,
                           'policy_dim': instance.policy_dim,
                           'lambda_penalty': metadata['lambda_penalty'],
                           'n_objs': metadata['n_objs'],
                           'split_score_func': metadata['split_score_func'],
                           'generator_type': metadata['generator_type'],
                           'use_control_variates': metadata['use_control_variates'],
                           'verbose': metadata['verbose'],
                           'device': cpp_models[0].get_device(),
                           **instance.tree_struct}
        instance.set_device(device)

        saved_lambdas = cpp_models[0].get_lambda_objs()
        instance.lambda_objs = (np.ones(instance.n_objs, dtype=numerical_dtype) if saved_lambdas is None
                                else np.ascontiguousarray(saved_lambdas, dtype=numerical_dtype))
        instance.feature_weights = cpp_models[0].get_feature_weights()
        instance.iteration = [model.get_iteration() for model in cpp_models]
        # Checkpoints written before total_iterations was saved fall back to learner 0's count.
        instance.total_iterations = int(file_metadata.get('total_iterations', metadata['iteration']))
        # The first reset() adds the loaded models' iterations itself.
        instance._consumed_steps = [0] * n_learners

        feature_mapping = cpp_models[0].get_feature_mapping()
        instance._feature_mapping_installed = is_valid_feature_mapping(
            feature_mapping, instance.input_dim,
            int(metadata.get('n_num_features', 0)), int(metadata.get('n_cat_features', 0)))
        instance.feature_mapping = feature_mapping if instance._feature_mapping_installed else None
        # Monotonic constraints are not supported by MultiGBTLearner.
        instance.monotonic_constraints = None
        return instance

    def get_schedule_learning_rates(self, model_idx: Optional[int] = None) -> Union[np.ndarray,
                                                                                    Tuple[np.ndarray,
                                                                                          ...]]:
        """
        Returns the learning rates of the schedulers.

        Args:
            model_idx (int, optional): The index of the model.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, ...]]: The learning rates.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, (list, tuple)), \
            "Model not initialized."

        if model_idx is not None:
            return self._cpp_models[model_idx].get_scheduler_lrs()
        return tuple(cpp_model.get_scheduler_lrs() for cpp_model in self._cpp_models)  # type: ignore

    def get_iteration(self, model_idx: Optional[int] = None) -> Union[int, Tuple[int, ...]]:
        """
        Returns the current iteration number.

        Args:
            model_idx (int, optional): The index of the model.

        Returns:
            Union[int, Tuple[int, int]]: The current iteration number.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, (list, tuple)), \
            "Model not initialized."
        if model_idx is not None:
            return self._cpp_models[model_idx].get_iteration()
        return tuple(cpp_model.get_iteration() for cpp_model in self._cpp_models)  # type: ignore

    def get_num_trees(self, model_idx: Optional[int] = None) -> Union[int, Tuple[int, ...]]:
        """
        Returns the total number of trees in the ensemble.

        Args:
            model_idx (int, optional): The index of the model.

        Returns:
            Union[int, Tuple[int, int]]: The total number of trees.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, (list, tuple)), \
            "Model not initialized."

        if model_idx is not None:
            _num_trees = self._cpp_models[model_idx].get_num_trees()
            if self.student_models is not None:
                _num_trees += self.student_models[model_idx].get_num_trees()
            return _num_trees

        num_trees = []
        for i in range(self.n_learners):
            _num_trees = self._cpp_models[i].get_num_trees()
            if self.student_models is not None:
                _num_trees += self.student_models[i].get_num_trees()
            num_trees.append(_num_trees)
        return tuple(num_trees)

    def set_bias(self, bias: Union[Union[NumericalData, float],
                                   List[Union[NumericalData, float]]],
                 model_idx: Optional[int] = None) -> None:
        """
        Sets the bias of the model.

        Args:
            bias (Union[Union[NumericalData, float], List[Union[NumericalData, float]]]): The bias value.
            model_idx (int, optional): model index to set bias to.
        """
        assert self._cpp_models is not None, "Model not initialized."
        try:
            if model_idx is None:
                assert isinstance(bias, (list, tuple)) and len(bias) == self.n_learners, \
                    "When model_idx is None, bias must be a list with length equal to n_learners"
                for i in range(self.n_learners):
                    self._cpp_models[i].set_bias(to_cpp_vector(bias[i]))
            else:
                assert not isinstance(bias, (list, tuple)), \
                    "When model_idx is specified, bias should not be a list or tuple"
                self._cpp_models[model_idx].set_bias(to_cpp_vector(bias))
        except RuntimeError as e:
            print(f"Caught an exception in GBRL: {e}")

    def set_feature_weights(self,
                            feature_weights: Union[NumericalData, float],
                            model_idx: Optional[int] = None) -> None:
        """
        Sets the feature weights of the model.

        Args:
            feature_weights (Union[NumericalData, float]): The feature weights.
            model_idx (int, optional): The index of the model.
        """
        assert self._cpp_models is not None, "Model not initialized."
        if isinstance(feature_weights, th.Tensor):
            assert (feature_weights >= 0).all(), "feature weights contains non-positive values"
        elif isinstance(feature_weights, np.ndarray):
            assert np.all(feature_weights >= 0), "feature weights contains non-positive values"
        else:
            assert feature_weights >= 0, "feature weights contains non-positive values"

        if model_idx is not None:
            raise ValueError(
                "MultiGBTLearner does not support per-sub-model feature weights: "
                "reset() rebuilds every sub-model from one shared set. Call "
                "set_feature_weights() without model_idx.")
        weights = to_cpp_vector(feature_weights)
        for i in range(self.n_learners):
            try:
                self._cpp_models[i].set_feature_weights(weights)
            except RuntimeError as e:
                print(f"Caught an exception in GBRL for model index {i}: {e}")
                return
        self.feature_weights = weights

    def get_bias(self, model_idx: Optional[int] = None) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        Returns the bias of the model.

        Args:
            model_idx (int, optional): The index of the model.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, ...]]: The bias.
        """
        if model_idx is None:
            return tuple(cpp_model.get_bias() for cpp_model in self._cpp_models)
        return self._cpp_models[model_idx].get_bias()  # type: ignore

    def get_feature_weights(self, model_idx: Optional[int] = None) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        Returns the feature weights of the model.

        Args:
            model_idx (int, optional): The index of the model.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, ...]]: The feature weights.
        """
        if model_idx is None:
            return tuple(cpp_model.get_feature_weights() for cpp_model in self._cpp_models)
        return self._cpp_models[model_idx].get_feature_weights()  # type: ignore

    def get_device(self, model_idx: Optional[int] = None) -> Union[str, Tuple[str, ...]]:
        """
        Returns the device the model is running on.

        Args:
            model_idx (int, optional): The index of the model.

        Returns:
            Union[str, Tuple[str, ...]]: The device.
        """
        if model_idx is None:
            return tuple(cpp_model.get_device() for cpp_model in self._cpp_models)
        return self._cpp_models[model_idx].get_device()  # type: ignore

    def get_export_data(self, model_idx: Optional[int] = None) -> Union[Dict, Tuple[Dict, ...]]:
        """Returns the export data for the ensemble(s), suitable for inference.

        Extracts a simplified representation of the trained ensemble that
        contains only the data needed for inference: split feature indices,
        split thresholds, optimizer-scaled leaf values, and bias. This is
        the same data that :meth:`export` writes to a C header file, but
        returned as a Python dictionary of NumPy arrays.

        .. note::
            Only numerical features are supported. Models trained with
            categorical features are not supported by this method.

        Args:
            model_idx (int, optional): Index of a specific sub-model to
                query. If ``None``, returns data for all sub-models.

        Returns:
            Union[Dict, Tuple[Dict, ...]]: Export data dictionary (or tuple
            of dictionaries when ``model_idx`` is ``None``). See
            :meth:`~gbrl.learners.gbt_learner.GBTLearner.get_export_data`
            for the dictionary schema.

        Raises:
            AssertionError: If the C++ models are not initialized.
        """
        assert self._cpp_models is not None, "Model not initialized."
        self._reject_student("get_export_data()")
        if model_idx is None:
            return tuple(cpp_model.get_export_data() for cpp_model in self._cpp_models)  # type: ignore
        return self._cpp_models[model_idx].get_export_data()  # type: ignore

    def get_tree(self, tree_idx: int,
                 model_idx: Optional[int] = None) -> Union[Dict, Tuple[Dict, ...]]:
        """Extract a single tree from the ensemble(s).

        Returns a dictionary (or tuple of dictionaries) containing all arrays
        that define the structure and predictions of one tree. The dict is
        suitable for serialization (e.g. via MPI) and can be inserted into
        another ensemble using :meth:`add_tree`.

        Parameters:
            tree_idx (int): 0-based index of the tree to extract.
            model_idx (int, optional): Index of a specific sub-model.
                If ``None``, extracts the tree from all sub-models.

        Returns:
            Union[Dict, Tuple[Dict, ...]]: Tree data dictionary (or tuple
            of dictionaries when ``model_idx`` is ``None``). See
            :meth:`~gbrl.learners.gbt_learner.GBTLearner.get_tree`
            for the dictionary schema.

        Raises:
            AssertionError: If the C++ models are not initialized.
            RuntimeError: If ``tree_idx`` is out of range.
        """
        assert self._cpp_models is not None, "Model not initialized."
        self._reject_student("get_tree()")
        if model_idx is None:
            return tuple(cpp_model.get_tree(tree_idx) for cpp_model in self._cpp_models)  # type: ignore
        return self._cpp_models[model_idx].get_tree(tree_idx)  # type: ignore

    def add_tree(self, tree_dict: Union[Dict, Tuple[Dict, ...]],
                 model_idx: Optional[int] = None) -> None:
        """Add a tree to the ensemble(s) from a dictionary.

        Appends the tree described by ``tree_dict`` to the end of the
        ensemble. This is the counterpart to :meth:`get_tree` for
        distributed ensemble synchronization (e.g. MPI broadcast).

        Parameters:
            tree_dict (Union[Dict, Tuple[Dict, ...]]): Tree data dictionary
                as returned by :meth:`get_tree`. When ``model_idx`` is ``None``,
                must be a tuple with one dict per sub-model.
            model_idx (int, optional): Index of a specific sub-model.
                If ``None``, adds the tree to all sub-models (``tree_dict``
                must be a tuple).

        Raises:
            AssertionError: If the C++ models are not initialized.
            RuntimeError: If the tree data is incompatible. When adding to all
                sub-models, none of them is changed.
        """
        assert self._cpp_models is not None, "Model not initialized."
        if model_idx is None:
            assert isinstance(tree_dict, tuple), \
                "tree_dict must be a tuple when model_idx is None"
            assert len(tree_dict) == len(self._cpp_models), \
                "tree_dict tuple length must match number of sub-models"
            iteration, total_iterations = list(self.iteration), self.total_iterations
            added = []
            try:
                for i, td in enumerate(tree_dict):
                    self._add_tree_to(i, td)
                    added.append(i)
            except Exception:
                for i in added:
                    self._cpp_models[i].remove_last_tree()
                self.iteration, self.total_iterations = iteration, total_iterations
                raise
        else:
            self._add_tree_to(model_idx, tree_dict)

    def _add_tree_to(self, model_idx: int, tree_dict: Dict) -> None:
        """Insert one tree and keep iteration counters in sync with the native model."""
        cpp_model = self._cpp_models[model_idx]
        before = cpp_model.get_iteration()
        cpp_model.add_tree(tree_dict)
        self.iteration[model_idx] = cpp_model.get_iteration()
        if model_idx == 0:
            self.total_iterations += self.iteration[0] - before

    def print_tree(self, tree_idx: int,
                   model_idx: Optional[int] = None) -> None:
        """
        Prints the tree at the given index.

        Args:
            tree_idx (int): The index of the tree to print.
            model_idx (int, optional): The index of the model to print.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, (list, tuple)), \
            "Model not initialized."
        self._reject_student("print_tree()")
        if model_idx is None:
            for i in range(self.n_learners):
                self._cpp_models[i].print_tree(tree_idx)
        else:
            self._cpp_models[model_idx].print_tree(tree_idx)

    def plot_tree(self, tree_idx: int, filename: str, model_idx: Optional[int] = None) -> None:
        """
        Plots the tree at the given index and saves it to a file.

        Args:
            tree_idx (int): The index of the tree to plot.
            filename (str): The filename to save the plot to.
            model_idx (int, optional): The index of the model to print.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, (list, tuple)), \
            "Model not initialized."
        self._reject_student("plot_tree()")

        filename = filename.rstrip('.')
        try:
            if model_idx is not None:
                self._cpp_models[model_idx].plot_tree(tree_idx, filename)
            else:
                for i in range(self.n_learners):
                    self._cpp_models[i].plot_tree(tree_idx, filename + f'_model_{i}')
        except RuntimeError as e:
            print(f"Caught an exception in GBRL: {e}")

    def tree_shap(self, tree_idx: int, features: NumericalData,
                  model_idx: Optional[int] = None,
                  *, return_base: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray], List]:
        """
        Computes SHAP values for a single tree (tree_idx).

        Based on Linear TreeSHAP (Yu et al., 2023): https://arxiv.org/pdf/2209.08192

        base + phi.sum(axis=1) == contribution of tree_idx to the prediction (not the full prediction).
        For Adam, the contribution is evaluated under the optimizer state from all preceding trees.

        Args:
            tree_idx (int): index of the tree to explain.
            features (NumericalData): input samples.
            model_idx (int, optional): which sub-model to use. Returns all sub-models when None.
            return_base (bool): if True, also return the per-sample base value.

        Returns:
            phi (np.ndarray) of shape (n_samples, n_features, output_dim).
            If return_base=True, returns (phi, base) where base is (n_samples, output_dim).
            If model_idx is None, returns a list with one entry per sub-model.
        """
        assert self._cpp_models is not None, "Model not initialized."
        args = self._shap_inputs(features, "tree_shap()")
        models = self._cpp_models if model_idx is None else [self._cpp_models[model_idx]]
        results = [(m.tree_shap_and_base if return_base else m.tree_shap)(tree_idx, *args) for m in models]
        return results if model_idx is None else results[0]  # type: ignore

    def shap(self, features: NumericalData,
             model_idx: Optional[int] = None,
             return_base: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray], List]:
        """
        Computes SHAP values for the entire ensemble (all trees summed).

        Based on Linear TreeSHAP (Yu et al., 2023): https://arxiv.org/pdf/2209.08192

        base + phi.sum(axis=1) == predict(x) for both SGD and Adam.
        For Adam, per-feature scores are approximate because GBRL uses the optimizer
        state from the real path through the trees, not from hypothetical alternative paths.

        Args:
            features (NumericalData): input samples.
            model_idx (int, optional): which sub-model to use. Returns all sub-models when None.
            return_base (bool): if True, also return the per-sample base value.

        Returns:
            phi (np.ndarray) of shape (n_samples, n_features, output_dim).
            If return_base=True, returns (phi, base) where base is (n_samples, output_dim).
            If model_idx is None, returns a list with one entry per sub-model.
        """
        assert self._cpp_models is not None, "Model not initialized."
        args = self._shap_inputs(features, "shap()")
        models = self._cpp_models if model_idx is None else [self._cpp_models[model_idx]]
        results = [(m.ensemble_shap_and_base if return_base else m.ensemble_shap)(*args) for m in models]
        return results if model_idx is None else results[0]  # type: ignore

    def set_device(self, device: Union[str, th.device],
                   model_idx: Optional[int] = None) -> None:
        """
        Sets the device the model should run on.

        Args:
            device (Union[str, th.device]): The device to set.
            model_idx (int, optional): Not supported; see below.

        Raises:
            ValueError: If model_idx is given, or if the models end up on
                different devices.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, (list, tuple)), \
            "Model not initialized."

        if model_idx is not None:
            raise ValueError(
                "Partial device placement is not supported: all MultiGBTLearner "
                "sub-models must share one device, because predict() feeds them "
                "the same input buffers. Call set_device() without model_idx.")
        self._move_to_device(device)

    def predict(self, features: NumericalData,  # type: ignore
                requires_grad: bool = True, start_idx: Optional[int] = None,
                stop_idx: Optional[int] = None, tensor: bool = True,
                model_idx: Optional[int] = None) -> Union[NumericalData, List[NumericalData]]:
        """
        Predicts the output for the given features.

        Args:
            features (NumericalData): Input features.
            requires_grad (bool, optional): Whether to compute gradients. Defaults to True.
            start_idx (int, optional): Start index for prediction. Defaults to 0.
            stop_idx (int, optional): Stop index for prediction. Defaults to None.
            tensor (bool, optional): Whether to return a tensor. Defaults to True.
            model_idx (int, optional): The index of the model to print.

        Returns:
            Union[NumericalData, List[NumericalData]]: The predicted output.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, (list, tuple)), \
            "Model not initialized."
        assert self.n_learners > 0, "No learners in the model."

        has_range = start_idx not in (None, 0) or stop_idx not in (None, 0)
        if self.student_models is not None and has_range:
            raise ValueError(
                "Ranged prediction (start_idx/stop_idx) is not supported when student "
                "models are attached. The combined tree sequence has no defined ordering. "
                "Call predict() without range arguments.")
        if stop_idx is None:
            stop_idx = 0

        if isinstance(features, th.Tensor):
            # Keep the float32 tensor alive while the C++ models read its buffer.
            self._save_memory = features.float()
            num_inputs, cat_inputs = get_tensor_info(self._save_memory), None
        else:
            num_inputs, cat_inputs = preprocess_features(self._mapping_input(features))

        def predict_model(i):
            models = [self._cpp_models[i]]
            if self.student_models is not None and self.student_models[i] is not None:
                models.append(self.student_models[i])
            preds = None
            for model in models:
                out = model.predict(num_inputs, cat_inputs, start_idx, stop_idx)
                out = out if isinstance(out, np.ndarray) else th.from_dlpack(out)
                preds = out if preds is None else preds + out
            return ensure_leaf_tensor_or_array(preds, tensor, requires_grad, self.device)

        indices = range(self.n_learners) if model_idx is None else [model_idx]
        predictions = [predict_model(i) for i in indices]
        self._save_memory = None
        return predictions if model_idx is None else predictions[0]

    def distil(self,  # type: ignore
               obs: NumericalData,
               targets: List[np.ndarray],  # type: ignore
               params: Dict,
               verbose: int = 0) -> Tuple[List[float], List[Dict]]:
        """
        Distills the model into a student model.

        Args:
            obs (NumericalData): Input observations.
            targets (np.ndarray): Target values.
            params (Dict): Distillation parameters.
            verbose (int, optional): Verbosity level. Defaults to 0.

        Returns:
            Tuple[List[float], List[Dict]]: The final loss and updated parameters.
        """
        assert self._cpp_models is not None, "Model not initialized."
        obs = self._mapping_input(obs)
        num_obs, cat_obs = preprocess_features(obs)
        students, tr_losses, out_params = [], [], []
        for i in range(self.n_learners):
            learner_params = params.copy()
            try:
                student, loss = train_student(obs, num_obs, cat_obs, targets[i], learner_params,
                                              self.input_dim, self.output_dim[i], self.policy_dim[i],
                                              self.device, self.feature_weights,
                                              self.params.get('distil_batch_size', 2048), verbose)
            except ValueError as exc:
                raise ValueError(f"Distillation failed for learner {i}: {exc}") from exc
            students.append(student)
            tr_losses.append(loss)
            out_params.append(learner_params)

        previous_students = self.student_models
        self.student_models = students
        try:
            self.reset()
        except Exception:
            self.student_models = previous_students
            raise
        return tr_losses, out_params

    def _reject_unsupported_matrix_representation(self, what: str) -> None:
        """Adam's per-tree contribution depends on each sample's optimizer state,
        so it cannot be written as one value per leaf (A @ V != predict(X)).
        """
        if uses_adam(self.optimizers):
            raise ValueError(
                f"{what} is not supported for models using the Adam optimizer. "
                f"Adam's per-tree contribution is sample-specific, so it cannot "
                f"be represented as one value per leaf. Use SGD.")

    def get_matrix_representation(self, features: NumericalData, model_idx: Optional[int] = None) -> \
            Tuple[Union[np.ndarray, List[np.ndarray]], Union[np.ndarray, List[np.ndarray]],
                  Union[np.ndarray, List[np.ndarray]], Union[int, List[int]],
                  Union[int, List[int]]]:
        """
        Converts input features into matrix representations required for compression.

        Args:
            features (NumericalData): Input feature batch of shape (n_samples, n_features),
                either as a NumPy array or a PyTorch tensor.
            model_idx (int, optional): The index of the model.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]: A tuple containing:
                - A (Union[np.ndarray, List[np.ndarray]]): Feature-to-leaf assignment matrix.
                - V (Union[np.ndarray, List[np.ndarray]]): Leaf value matrix.
                - n_leaves_per_tree (Union[np.ndarray, List[np.ndarray]]): Number of leaves in each tree.
                - n_leaves (Union[int, List[int]]): Total number of leaves.
                - n_trees (Union[int, List[int]]): Total number of trees.
        """
        assert self._cpp_models is not None, "Model not initialized."
        self._reject_unsupported_matrix_representation("get_matrix_representation()")
        self._reject_student("get_matrix_representation()")
        if isinstance(features, th.Tensor):
            features = features.detach().cpu().numpy().astype(np.single)
        num_features, cat_features = preprocess_features(self._mapping_input(features))
        if model_idx is not None:
            return self._cpp_models[model_idx].get_matrix_representation(num_features, cat_features)
        representations = [m.get_matrix_representation(num_features, cat_features) for m in self._cpp_models]
        return tuple(list(part) for part in zip(*representations))  # type: ignore

    def compress(self, trees_to_keep: int, gradient_steps: int, features: NumericalData,
                 actions: Optional[th.Tensor] = None, log_std: Optional[th.Tensor] = None,
                 method: str = 'first_k', dist_type: str = 'supervised_learning',
                 optimizer_kwargs: Optional[Dict[str, Any]] = None,
                 least_squares_W: bool = True, temperature: float = 1.0, lambda_reg: float = 1.0,
                 model_idx: Optional[int] = None, **kwargs) -> Union[float, List[float]]:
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
            model_idx (int, optional): The index of the model.
            **kwargs: Additional keyword arguments passed to the compressor.

        Returns:
            Union[float, list[float]]: Final loss value after compression.
        """
        assert actions is not None or dist_type == 'supervised_learning', \
            "Cannot compress a policy without actions unless using supervised_learning mode"
        indices = range(self.n_learners) if model_idx is None else [model_idx]
        for i in indices:
            check_trees_to_keep(trees_to_keep, self.get_num_trees(model_idx=i))
        representation = self.get_matrix_representation(features, model_idx)
        compressor_kwargs = {'gradient_steps': gradient_steps, 'method': method,
                             'optimizer_kwargs': optimizer_kwargs, 'temperature': temperature,
                             'lambda_reg': lambda_reg, **kwargs}
        losses = []
        for pos, i in enumerate(indices):
            model_representation = (representation if model_idx is not None
                                    else tuple(part[pos] for part in representation))
            losses.append(compress_model(self._cpp_models[i], model_representation, trees_to_keep,
                                         self.output_dim[i], self.device, actions, log_std, dist_type,
                                         least_squares_W, compressor_kwargs))
            if self.verbose > 0:
                print(f"Finished compressing model {i} - compressed model has "
                      f"{self.get_num_trees(model_idx=i)} trees")
        return losses if model_idx is None else losses[0]

    def print_ensemble_metadata(self, model_idx: Optional[int] = None) -> None:
        """
        Prints the metadata of the ensemble.

        Args:
            model_idx (int, optional): The index of the model.
        """
        assert self._cpp_models is not None and isinstance(self._cpp_models, list), \
            "Model not initialized."

        if model_idx is not None:
            self._cpp_models[model_idx].print_ensemble_metadata()
        else:
            for i in range(self.n_learners):
                self._cpp_models[i].print_ensemble_metadata()

    def __copy__(self):
        """Copy Python state and native ensembles independently."""
        result = type(self).__new__(type(self))
        excluded = {'_cpp_models', 'student_models', '_memory'}
        result.__dict__ = deepcopy({k: v for k, v in self.__dict__.items() if k not in excluded})
        result._memory = []
        result._cpp_models = [GBRL_CPP(m) for m in self._cpp_models] if self._cpp_models is not None else None
        result.student_models = (None if self.student_models is None else
                                 [GBRL_CPP(m) if m is not None else None for m in self.student_models])
        return result
