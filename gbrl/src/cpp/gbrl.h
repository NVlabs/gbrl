//////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2024-2026, NVIDIA Corporation. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.
//////////////////////////////////////////////////////////////////////////////

/**
 * @file gbrl.h
 * @brief Main GBRL (Gradient Boosted Reinforcement Learning) class
 * 
 * Provides the primary interface for training and using gradient boosted
 * tree ensembles. Supports both CPU and GPU execution, model serialization,
 * SHAP value computation, and various training configurations.
 */

#ifndef GBRL_H
#define GBRL_H

#include <string>
#include <tuple>
#include <vector>

#include "node.h"
#include "optimizer.h"
#include "loss.h"
#include "split_candidate_generator.h"
#include "types.h"
#include "ensemble_io.h"

#ifdef USE_CUDA
#include "cuda_types.h"
#endif

/**
 * @brief Main class for Gradient Boosted Reinforcement Learning
 * 
 * GBRL implements gradient boosted decision tree ensembles with support
 * for multi-output regression, custom optimization strategies, and both
 * CPU and GPU acceleration. Designed for reinforcement learning applications
 * but applicable to general supervised learning tasks.
 */
class GBRL {
    public:
        /**
         * @brief Construct GBRL model with enum parameters
         * 
         * @param input_dim Number of numerical input features
         * @param output_dim Dimensionality of output space
         * @param policy_dim Dimensionality of policy (for RL applications)
         * @param max_depth Maximum depth of individual trees
         * @param min_data_in_leaf Minimum samples required in each leaf
         * @param n_bins Number of candidate bins for splits
         * @param par_th Parallelization threshold
         * @param cv_beta Control variates beta parameter
         * @param split_score_func Scoring function for splits (L2/Cosine)
         * @param generator_type Candidate generation method (Uniform/Quantile)
         * @param use_control_variates Whether to use control variates
         * @param batch_size Training batch size
         * @param grow_policy Tree growing strategy (Greedy/Oblivious)
         * @param verbose Verbosity level
         * @param _device Device for computation (CPU/GPU)
         * @param _learner_name Name identifier for this learner (default: "GBRL")
         */
        GBRL(
            int input_dim, int output_dim, int policy_dim,
            int max_depth, int min_data_in_leaf,
            int n_bins, int par_th, float cv_beta,
            scoreFunc split_score_func,
            generatorType generator_type,
            bool use_control_variates,
            int batch_size,
            growPolicy grow_policy,
            int n_objs,
            int verbose,
            float lambda_penalty,
            deviceType _device,
            std::string _learner_name = "GBRL"
        );
        
        /**
         * @brief Construct GBRL model with string parameters
         * 
         * @param input_dim Number of numerical input features
         * @param output_dim Dimensionality of output space
         * @param policy_dim Dimensionality of policy (for RL applications)
         * @param max_depth Maximum depth of individual trees
         * @param min_data_in_leaf Minimum samples required in each leaf
         * @param n_objs Number of objectives for multi-objective tasks
         * @param n_bins Number of candidate bins for splits
         * @param par_th Parallelization threshold
         * @param cv_beta Control variates beta parameter
         * @param split_score_func Scoring function name ("L2"/"Cosine")
         * @param generator_type Candidate generation method ("Uniform"/"Quantile")
         * @param use_control_variates Whether to use control variates
         * @param batch_size Training batch size
         * @param grow_policy Tree growing strategy ("Greedy"/"Oblivious")
         * @param verbose Verbosity level
         * @param _device Device for computation ("cpu"/"gpu")
         * @param _learner_name Name identifier for this learner (default: "GBRL")
         * @param n_mono_constraints Number of monotonic constraints (default: 0)
         */
        GBRL(
            int input_dim, int output_dim, int policy_dim,
            int max_depth, int min_data_in_leaf,
            int n_bins, int par_th, float cv_beta,
            std::string split_score_func,
            std::string generator_type,
            bool use_control_variates,
            int batch_size,
            std::string grow_policy,
            int n_objs,
            int verbose,
            float lambda_penalty,
            std::string _device,
            std::string _learner_name = "GBRL",
            int n_mono_constraints = 0
        );
        
        /**
         * @brief Construct GBRL model by loading from file
         * 
         * @param filename Path to saved model file
         */
        GBRL(const std::string& filename);
        
        /**
         * @brief Copy constructor
         * 
         * @param other GBRL model to copy from
         */
        GBRL(GBRL& other);
        
        /**
         * @brief Destructor - frees all allocated resources
         */
        ~GBRL();
        
        /**
         * @brief Compute SHAP values for a single tree
         *
         * @param tree_idx Index of tree to explain
         * @param obs Numerical observations
         * @param categorical_obs Categorical observations
         * @param n_samples Number of samples
         * @param norm Normalization values
         * @param base_poly Base polynomial coefficients
         * @param offset Offset polynomial coefficients
         * @param base_values Optional out-parameter (n_samples × output_dim, zero-initialised
         *        by caller). When non-null, accumulates the per-sample SHAP base value:
         *        sum over leaf nodes of (effective_delta × cond_prob) for this tree.
         *        For Adam, the base is sample-specific because effective_delta depends on
         *        the frozen pre-tree moment state of each sample.
         * @return Pointer to SHAP values array (n_samples × n_features × output_dim), caller must free
         */
        float* tree_shap(
            const int tree_idx,
            const float *obs,
            const char *categorical_obs,
            const int n_samples,
            float *norm,
            float *base_poly,
            float *offset,
            float *base_values = nullptr
        );

        /**
         * @brief Compute SHAP values for entire ensemble
         *
         * @param obs Numerical observations
         * @param categorical_obs Categorical observations
         * @param n_samples Number of samples
         * @param norm Normalization values
         * @param base_poly Base polynomial coefficients
         * @param offset Offset polynomial coefficients
         * @param base_values Optional out-parameter (n_samples × output_dim, zero-initialised
         *        by caller). When non-null, accumulates the sample-specific SHAP base:
         *        model bias plus the sum over all trees of each tree's expected effective
         *        contribution under the path distribution. Satisfies:
         *        base_values[s] + sum_f(phi_f(x_s)) == predict(x_s).
         *        For SGD, base is identical across samples. For Adam, it is sample-specific
         *        because each tree's effective leaf values depend on the sample's Adam state.
         * @return Pointer to SHAP values array (n_samples × n_features × output_dim), caller must free
         */
        float* ensemble_shap(
            const float *obs,
            const char *categorical_obs,
            const int n_samples,
            float *norm,
            float *base_poly,
            float *offset,
            float *base_values = nullptr
        );
        
        /**
         * @brief Check whether the extension was built with CUDA support.
         *
         * This is compile-time only. It does not check that a usable CUDA
         * device exists at runtime.
         *
         * @return true if compiled with CUDA support
         */
        static bool cuda_available();
        
        /**
         * @brief Move model to specified device
         * 
         * @param _device Target device (CPU/GPU)
         */
        void to_device(deviceType _device);
        
        /**
         * @brief Get current device as string
         * 
         * @return Device name ("cpu" or "gpu")
         */
        std::string get_device();
        
        /**
         * @brief Get learner name
         * 
         * @return Learner name identifier
         */
        std::string get_learner_name();
        
        /**
         * @brief Save model to binary file
         * 
         * @param filename Output file path
         * @return 0 on success, error code otherwise
         */
        int saveToFile(const std::string& filename);
        
        /**
         * @brief Export model to C header file for deployment
         * 
         * @param filename Output header file path
         * @param modelname Name for the generated model
         * @param export_format Numerical format ("float"/"fxp8"/"fxp16")
         * @param export_type Export style ("full"/"compact")
         * @param prefix String prefix for generated symbols
         * @return 0 on success, error code otherwise
         */
        int exportModel(
            const std::string& filename,
            const std::string& modelname,
            const std::string& export_format,
            const std::string &export_type,
            const std::string& prefix
        );
        
        /**
         * @brief Load model from binary file
         * 
         * @param filename Input file path
         * @return 0 on success, error code otherwise
         */
        int loadFromFile(const std::string& filename);
        
        /**
         * @brief Validate ensemble consistency
         * 
         * Performs sanity checks on ensemble structure.
         */
        void ensemble_check();
        /**
         * @brief Perform single gradient boosting step
         * 
         * Adds one tree to ensemble by fitting to provided gradients.
         * 
         * @param obs Numerical observations
         * @param categorical_obs Categorical observations
         * @param grads Gradient values to fit
         * @param n_samples Number of samples
         * @param n_num_features Number of numerical features
         * @param n_cat_features Number of categorical features
         */
        void step(
            dataHolder<const float> *obs,
            dataHolder<const char> *categorical_obs,
            dataHolder<float> *grads,
            dataHolder<const float> *obj_labels,
            const int n_samples,
            const int n_num_features,
            const int n_cat_features,
            const int default_obj_idx = 0
        );

        /**
         * @brief Generate predictions from ensemble
         * 
         * @param obs Numerical observations
         * @param categorical_obs Categorical observations
         * @param n_samples Number of samples
         * @param n_num_features Number of numerical features
         * @param n_cat_features Number of categorical features
         * @param start_tree_idx Starting tree index (inclusive)
         * @param stop_tree_idx Stopping tree index (exclusive)
         * @return Pointer to predictions (n_samples x output_dim), caller must free
         */
        float* predict(
            dataHolder<const float> *obs,
            dataHolder<const char> *categorical_obs,
            const int n_samples,
            const int n_num_features,
            const int n_cat_features,
            int start_tree_idx,
            int stop_tree_idx
        );

        /**
         * @brief Average per-objective leaf densities across the ensemble
         *
         * For each sample, accumulates the per-objective density vector of every
         * leaf it lands in and divides by the number of traversed trees. Because
         * each leaf's density vector sums to 1, every output row sums to 1 and can
         * be read as a distribution over objectives/label classes.
         *
         * Unlike predict(), no bias, learning rate, or optimizer is applied.
         *
         * @param obs Numerical observations
         * @param categorical_obs Categorical observations
         * @param n_samples Number of samples
         * @param n_num_features Number of numerical features
         * @param n_cat_features Number of categorical features
         * @param start_tree_idx Starting tree index (inclusive)
         * @param stop_tree_idx Stopping tree index (exclusive, 0 means all trees)
         * @return Pointer to densities (n_samples x n_objs), caller must free
         */
        float* predict_densities(
            dataHolder<const float> *obs,
            dataHolder<const char> *categorical_obs,
            const int n_samples,
            const int n_num_features,
            const int n_cat_features,
            int start_tree_idx,
            int stop_tree_idx
        );

        /**
         * @brief Train ensemble on dataset
         * 
         * Main training loop that grows ensemble for specified iterations.
         * 
         * @param obs Numerical observations
         * @param categorical_obs Categorical observations
         * @param targets Target values (n_samples x output_dim)
         * @param iterations Number of boosting iterations
         * @param n_samples Number of samples
         * @param n_num_features Number of numerical features
         * @param n_cat_features Number of categorical features
         * @param shuffle Whether to shuffle data each iteration
         * @param _loss_type Loss function name (default: "MultiRMSE")
         * @return Final loss value
         */
        float fit(
            dataHolder<float> *obs,
            dataHolder<char> *categorical_obs,
            dataHolder<float> *targets,
            int iterations,
            const int n_samples,
            const int n_num_features,
            const int n_cat_features,
            bool shuffle = true,
            std::string _loss_type = "MultiRMSE"
        );
        
#ifdef USE_CUDA
        /**
         * @brief Perform single boosting step on GPU (internal)
         * 
         * @param dataset Training dataset on GPU
         */
        void _step_gpu(dataSet *dataset);
        
        /**
         * @brief Train ensemble on GPU (internal)
         * 
         * @param obs Numerical observations
         * @param categorical_obs Categorical observations
         * @param targets Target values
         * @param indices Sample indices
         * @param n_iterations Number of iterations
         * @param n_samples Number of samples
         * @param shuffle Whether to shuffle data
         * @return Final loss value
         */
        float _fit_gpu(
            dataHolder<float> *obs,
            dataHolder<char> *categorical_obs,
            dataHolder<float> *targets,
            std::vector<int> indices,
            const int n_iterations,
            const int n_samples,
            bool shuffle
        );
#endif

        /**
         * @brief Set global bias term
         * 
         * Sets the global bias/intercept term for the ensemble output. Supports both CPU
         * and GPU data through the dataHolder interface, with automatic device-to-device
         * transfers.
         * 
         * @param bias Bias values (output_dim) wrapped in dataHolder with device info
         * @param output_dim Output dimensionality (must match metadata->output_dim)
         * @throws std::runtime_error if output_dim doesn't match metadata->output_dim
         */
        void set_bias(dataHolder<const float> *bias, const int output_dim);
        
        /**
         * @brief Set global bias term
         * 
         * Sets the global bias/intercept term for the ensemble output. Supports both CPU
         * and GPU data through the dataHolder interface, with automatic device-to-device
         * transfers.
         * 
         * @param lambdas lambda objective values wrapped in dataHolder with device info
         * @param n_objs Number of objects (must match metadata->n_objs)
         * @throws std::runtime_error if n_objs doesn't match metadata->n_objs
         */
        void set_lambda_objs(dataHolder<const float> *lambdas, const int n_objs);
        
        /**
         * @brief Set per-feature importance weights
         * 
         * Sets the importance weight for each input feature. These weights are used during
         * split scoring to scale the contribution of each feature. Supports both CPU and GPU
         * data through the dataHolder interface, with automatic device-to-device transfers.
         * 
         * @param feature_weights Feature weights (input_dim) wrapped in dataHolder with device info
         * @param input_dim Input dimensionality (must match metadata->input_dim)
         * @throws std::runtime_error if input_dim doesn't match metadata->input_dim
         */
        void set_feature_weights(dataHolder<float> *feature_weights, const int input_dim);
        
        /**
         * @brief Set feature mapping for mixed categorical/numerical inputs
         * 
         * Configures how original feature indices map to internal feature representations,
         * enabling proper handling of datasets with both numerical and categorical features.
         * Creates 4 internal arrays:
         * - feature_mapping: Maps original feature indices to internal indices (stored for export)
         * - mapping_numerics: Flags indicating numerical (true) vs categorical (false) features (stored for export)
         * - reverse_num_feature_mapping: Maps internal numerical feature indices back to original (used in computation)
         * - reverse_cat_feature_mapping: Maps internal categorical feature indices back to original (used in computation)
         * 
         * Only the two reverse mapping arrays are actively used during training/prediction for
         * looking up feature weights. The forward mapping arrays are maintained for model
         * serialization and documentation purposes.
         * 
         * @param feature_mapping Array mapping original feature indices to internal indices (length: input_dim)
         * @param mapping_numerics Boolean array indicating if each original feature is numerical (length: input_dim)
         * @param input_dim Total number of input features (must match metadata->input_dim)
         */
        void set_feature_mapping(const int *feature_mapping, const bool *mapping_numerics, const int input_dim);
        
        void set_monotonic_constraints(const int *feature_indices, const int *output_idx, const int *constraint, const int n_constraints);

        /**
         * @brief Read back the monotonic constraints into host buffers.
         *
         * Copies n_mono_constraints entries into each output vector, from device
         * memory when running on GPU.  Needed so Python can reconstruct its
         * constraint dictionary after loading a model.
         */
        void get_monotonic_constraints(std::vector<int> &feature_indices,
                                       std::vector<int> &output_idx,
                                       std::vector<int> &constraint);
        /**
         * @brief Get current bias term
         * 
         * @return Pointer to bias array
         */
        float* get_bias();
        
        /**
         * @brief Get current feature weights
         * 
         * @return Pointer to feature weights array
         */
        float* get_feature_weights();

        /**
         * @brief Get the per-objective lambda weights
         *
         * Returns a newly allocated copy of length n_objs; the caller owns it.
         *
         * @return Pointer to lambda weights array, or nullptr if unset
         */
        float* get_lambda_objs();
        
        /**
         * @brief Get feature mapping arrays
         * 
         * Returns copies of feature_mapping and mapping_numerics arrays.
         * Caller must delete[] both returned pointers.
         * 
         * @param feature_mapping Output pointer to feature mapping array (int*)
         * @param mapping_numerics Output pointer to numerics mask array (bool*)
         */
        void get_feature_mapping(int*& feature_mapping, bool*& mapping_numerics);
        
        /**
         * @brief Get learning rates from all schedulers
         * 
         * @return Pointer to learning rates array
         */
        float* get_scheduler_lrs();

        /**
         * @brief Get number of trees in ensemble
         * 
         * @return Current tree count
         */
        int get_num_trees();
        
        /**
         * @brief Get current training iteration
         * 
         * @return Iteration number
         */
        int get_iteration();

        /**
         * @brief Configure optimizer for tree range
         * 
         * @param algo Optimizer algorithm (SGD/Adam)
         * @param scheduler_func Learning rate scheduler (Const/Linear)
         * @param init_lr Initial learning rate
         * @param start_idx Starting tree index for this optimizer
         * @param stop_idx Stopping tree index for this optimizer
         * @param stop_lr Final learning rate (for Linear scheduler)
         * @param T Total iterations (for Linear scheduler)
         * @param beta_1 Adam beta_1 parameter
         * @param beta_2 Adam beta_2 parameter
         * @param eps Adam epsilon parameter
         * @param shrinkage Shrinkage/learning rate multiplier
         */
        void set_optimizer(
            optimizerAlgo algo,
            schedulerFunc scheduler_func,
            float init_lr,
            int start_idx,
            int stop_idx,
            float stop_lr,
            int T,
            float beta_1,
            float beta_2,
            float eps,
            float shrinkage
        );

        /**
         * @brief Print tree structure to console
         * 
         * @param tree_idx Index of tree to print
         */
        void print_tree(int tree_idx);
        
        /**
         * @brief Print ensemble metadata to console
         */
        void print_ensemble_metadata();
        
        /**
         * @brief Export tree visualization to DOT file
         * 
         * @param tree_idx Index of tree to plot
         * @param filename Output DOT file path
         */
        void plot_tree(int tree_idx, const std::string &filename);

        /**
         * @brief Get pointer to ensemble data structure
         * 
         * @return Pointer to ensembleData
         */
        ensembleData* get_ensemble_data();

        /**
         * @brief Generate matrix representation (A, V) for tree ensemble compression
         * 
         * Converts the tree ensemble into a matrix factorization form where A is a
         * binary matrix indicating which leaves are activated by each sample, and V
         * contains the scaled leaf values. This representation enables compression
         * analysis and optimization.
         * 
         * @param obs Numerical feature observations (n_samples x n_num_features)
         * @param categorical_obs Categorical feature observations (n_samples x n_cat_features)
         * @param n_samples Number of data samples
         * @param n_num_features Number of numerical features
         * @param n_cat_features Number of categorical features
         * @return Pointer to matrixRepresentation structure containing A, V matrices
         */
        matrixRepresentation* get_matrix_representation(const float *obs, const char *categorical_obs, const int n_samples, const int n_num_features, const int n_cat_features);
        
        /**
         * @brief Compress ensemble by selecting subset of trees and leaves
         * 
         * Applies correction matrix W to maintain prediction accuracy, then creates
         * a compressed ensemble containing only the specified trees and leaves. Updates
         * metadata to reflect compressed dimensions and replaces internal ensemble data.
         * 
         * @param n_compressed_leaves Number of leaves in compressed ensemble
         * @param n_compressed_trees Number of trees in compressed ensemble
         * @param leaf_indices Indices of leaves to retain (length n_compressed_leaves)
         * @param tree_indices Indices of trees to retain (length n_compressed_trees)
         * @param new_tree_indices New starting leaf indices for trees (length n_compressed_trees)
         * @param W Correction matrix to apply before compression (n_leaves+1 x output_dim)
         */
        void compress_ensemble(const int n_compressed_leaves, const int n_compressed_trees, const int *leaf_indices, const int *tree_indices, const int *new_tree_indices, const float *W);

        exportData* get_ensemble_export_data();

        /**
         * @brief Extract a single tree from the ensemble
         * 
         * Returns a treeData struct containing copies of all arrays
         * for the specified tree. Caller owns all memory.
         * 
         * @param tree_idx 0-based index of the tree to extract
         * @return Pointer to treeData struct
         */
        treeData* get_tree(int tree_idx);

        /**
         * @brief Add a tree to the ensemble
         * 
         * Appends tree data to the end of the ensemble. This is the
         * counterpart to get_tree() for distributed ensemble synchronization.
         * Updates n_trees, n_leaves, and iteration.
         * 
         * @param tdata Tree data to append (arrays are copied, caller retains ownership)
         */
        void add_tree(const treeData *tdata);

        /** @brief Undo the most recent add_tree(). */
        void remove_last_tree();


        ensembleData *edata;                /**< Ensemble parameter data */
        ensembleMetaData *metadata;         /**< Ensemble metadata */
        serializationHeader sheader;        /**< Serialization header */
        std::vector<Optimizer*> opts;       /**< Optimizers for leaf updates */
        deviceType device = unspecified;    /**< Current compute device */
        bool parallel_predict = true;       /**< Enable parallel prediction */
        std::string learner_name = "GBRL";  /**< Name identifier for this learner */
        /** @brief Monotonic projections in THIS model's last step()/fit() that hit
         *  the pass limit. Copied out of the thread-local counter at the end of
         *  each call so the value belongs to one model and cannot be observed
         *  from another. */
        int n_nonconverged_projections = 0;

#ifdef USE_CUDA
        SGDOptimizerGPU** cuda_opt = nullptr;  /**< GPU optimizers */
        int n_cuda_opts;                       /**< Number of GPU optimizers */
#endif 
};

#ifdef USE_CUDA
/**
 * @brief Validate CUDA device availability
 * 
 * @return true if valid CUDA device is available
 */
bool valid_device();
#endif

#endif // GBRL_H 