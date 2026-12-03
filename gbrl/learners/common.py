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
"""Helpers shared by GBTLearner and MultiGBTLearner."""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch as th

from gbrl import GBRL_CPP
from gbrl.common.compression import ParametricActorCompression, TreeCompression
from gbrl.common.utils import get_index_mapping, get_poly_vectors, numerical_dtype


def uses_adam(optimizers: Optional[List[Dict]]) -> bool:
    return any(str(opt.get('algo', 'SGD')).lower() == 'adam' for opt in optimizers or [])


def remaining_schedule(optimizer: Dict, trained_iterations: int, name: str = '') -> Dict:
    """Optimizer config whose linear schedule continues after trained_iterations.

    An exhausted schedule holds its final rate (stop_lr).
    """
    config = optimizer.copy()
    if str(config.get('scheduler', 'Const')).lower() != 'linear':
        return config
    horizon = config.get('T')
    if horizon is None:
        raise ValueError(f"Linear scheduler{name} requires 'T' (total number of iterations)")
    remaining = horizon - trained_iterations
    if remaining > 0:
        config['T'] = remaining
        return config
    config['scheduler'] = 'Const'
    config['init_lr'] = config.get('stop_lr', config['init_lr'])
    config.pop('T', None)
    config.pop('stop_lr', None)
    return config


def tree_struct_from_metadata(metadata: Dict) -> Dict:
    keys = ('max_depth', 'min_data_in_leaf', 'n_bins', 'par_th', 'batch_size', 'grow_policy')
    return {key: metadata[key] for key in keys}


def shap_poly_vectors(max_depth: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(norm_values, base_poly, offset) for Linear TreeSHAP, in the order the C++ calls take them."""
    base_poly, norm_values, offset = get_poly_vectors(max_depth, numerical_dtype)
    return (np.ascontiguousarray(norm_values), np.ascontiguousarray(base_poly),
            np.ascontiguousarray(offset))


def train_student(obs: np.ndarray, num_obs, cat_obs, targets: np.ndarray, params: Dict,
                  input_dim: int, output_dim: int, policy_dim: int, device: str,
                  feature_weights: np.ndarray, batch_size: int, verbose: int) -> Tuple[object, float]:
    """Build and fit a distillation student; returns (student, final loss).

    Fits params['min_steps'] iterations, then adds up to 500 at a time until the
    loss is below params['min_distillation_loss'] (default 0.1) or
    params['limit_steps'] is reached. params['min_steps'] is updated in place.
    """
    student = GBRL_CPP(input_dim=input_dim, output_dim=output_dim, policy_dim=policy_dim,
                       split_score_func='L2', generator_type='Quantile', use_control_variates=False,
                       device=device, max_depth=params.get('distil_max_depth', 6),
                       verbose=verbose, batch_size=batch_size)
    student.set_feature_weights(np.ascontiguousarray(feature_weights, dtype=numerical_dtype))
    mapping, numerical_mask = get_index_mapping(obs)
    student.set_feature_mapping(np.ascontiguousarray(mapping), np.ascontiguousarray(numerical_mask))
    try:
        student.set_optimizer(algo='SGD', init_lr=params.get('distil_lr', 0.1),
                              start_idx=0, stop_idx=output_dim)
    except RuntimeError as exc:
        raise ValueError(f"Invalid GBRL distillation optimizer configuration: {exc}") from exc

    targets = np.ascontiguousarray(targets, dtype=numerical_dtype)
    student.set_bias(np.atleast_1d(np.mean(targets, axis=0)).astype(numerical_dtype))
    loss = student.fit(num_obs, cat_obs, targets, params['min_steps'])
    while loss > params.get('min_distillation_loss', 0.1) and params['min_steps'] < params['limit_steps']:
        steps = min(500, params['limit_steps'] - params['min_steps'])
        loss = student.fit(num_obs, cat_obs, targets, steps, shuffle=False)
        params['min_steps'] += steps
    return student, loss


def check_trees_to_keep(trees_to_keep: int, n_trees: int) -> None:
    if trees_to_keep <= 0:
        raise ValueError(f"trees_to_keep must be > 0, got {trees_to_keep}")
    if trees_to_keep >= n_trees:
        raise ValueError(f"trees_to_keep ({trees_to_keep}) must be < the current number of trees ({n_trees})")


def compress_model(cpp_model, representation, trees_to_keep: int, output_dim: int, device: str,
                   actions: Optional[th.Tensor], log_std: Optional[th.Tensor], dist_type: str,
                   least_squares_W: bool, compressor_kwargs: Dict) -> float:
    """Select trees_to_keep trees, refit their leaf weights and write them back.

    Args:
        representation: output of get_matrix_representation() for cpp_model.
        compressor_kwargs: gradient_steps, method, optimizer_kwargs, temperature,
            lambda_reg and any extra compressor options.

    Returns:
        float: the final compression loss.
    """
    A, V, n_leaves_per_tree, n_leaves, n_trees = representation
    A = th.tensor(A, dtype=th.float32, device=device)
    V = th.tensor(V, dtype=th.float32, device=device)
    n_leaves_per_tree = th.tensor(n_leaves_per_tree, dtype=th.int64, device=device)
    params = {'k': n_trees - trees_to_keep, 'n_leaves': n_leaves, 'n_trees': n_trees,
              'n_leaves_per_tree': n_leaves_per_tree, 'output_dim': output_dim, 'device': device,
              **compressor_kwargs}
    if actions is not None:
        if dist_type in ('gaussian', 'normal', 'diag_gaussian'):
            assert log_std is not None, "log_std must be provided for Gaussian policy compression"
        parameters, losses = ParametricActorCompression(**params, dist_type=dist_type).compress(
            A, V, actions, log_std)
    else:
        parameters, losses = TreeCompression(**params, least_squares_W=least_squares_W).compress(A, V)
    if not losses:
        raise RuntimeError("No losses computed by compressor during compression operation")

    leaves_selection, tree_selection, W, n_compressed_trees, n_compressed_leaves = parameters
    leaf_indices = leaves_selection.nonzero()[0].astype(np.int32)
    tree_indices = tree_selection.nonzero()[0].astype(np.int32)
    # W rows: 0 is the bias, i + 1 is leaf i.
    W_compressed = W[np.concatenate([[0], leaf_indices + 1])].astype(np.single)
    new_tree_indices = np.zeros(n_compressed_trees, dtype=np.int32)
    if n_compressed_trees > 1:
        kept_leaf_counts = n_leaves_per_tree.cpu().numpy()[tree_indices]
        new_tree_indices[1:] = np.cumsum(kept_leaf_counts)[:-1].astype(np.int32)
    cpp_model.compress(n_compressed_leaves, n_compressed_trees, leaf_indices, tree_indices,
                       new_tree_indices, W_compressed)
    return losses[-1]
