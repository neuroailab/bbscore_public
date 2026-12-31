import torch
import numpy as np
from typing import List, Optional, Dict, Tuple, Union
from sklearn.metrics import r2_score

# Assuming these exist in your utils/base
from .base import BaseMetric
from .utils import (
    run_kfold_cv,
    run_eval,
    pearson_correlation_scorer
)


class TorchAdaptiveRidgeCV:
    """
    Adaptive Ridge with Modulo-Based Feature Selection.

    Features:
    - Handles 'aligned' datasets (multiples of 1024 features) and general datasets.
    - Supports 'exclude_diagonal' for surgical removal of self-history.
    - Robust against empty feature selections (returns intercept-only).
    - Fixes dtype mismatch during intercept calculation.
    """

    def __init__(
        self,
        alphas: List[float],
        device: str = "cuda",
        val_fraction: float = 0.1,
        active_regions: List[str] = [],
        add_diagonal: bool = False,
        exclude_diagonal: bool = False,
        diagonal_mode: str = "all_lags",  # "all_lags" or "last_lag_only"
        regions_dict: Optional[Dict[str, Tuple[int, int]]] = None,
        feature_period: int = 1024,
        chunk_size: int = 50000,
        seed: Optional[int] = None,
        enable_rescaling: bool = True,
    ):
        self.alphas = sorted(alphas, reverse=True)
        self.device = device
        self.val_fraction = val_fraction
        self.active_regions = active_regions
        self.diagonal_mode = diagonal_mode
        self.add_diagonal = add_diagonal
        self.exclude_diagonal = exclude_diagonal
        self.feature_period = feature_period
        self.chunk_size = chunk_size
        self.seed = seed
        self.enable_rescaling = enable_rescaling

        self.regions_dict = regions_dict or {
            "V1": (0, 512),
            "IT": (512, 832),
            "V4": (832, 1024),
        }
        self.coef_: Optional[torch.Tensor] = None
        self.intercept_: Optional[torch.Tensor] = None

    def _get_base_mask(self, n_features: int, device) -> torch.Tensor:
        """
        Returns a Boolean Mask (size n_features) selecting all columns 
        that belong to the active regions across ALL blocks.
        """
        block_mask = torch.zeros(
            self.feature_period, dtype=torch.bool, device=device)

        if "ALL" in self.active_regions:
            block_mask[:] = True
        else:
            for r in self.active_regions:
                if r in self.regions_dict:
                    start, end = self.regions_dict[r]
                    # Clamp indices to the current period to prevent out-of-bounds
                    start = max(0, min(start, self.feature_period))
                    end = max(0, min(end, self.feature_period))
                    if start < end:
                        block_mask[start:end] = True

        n_repeats = (n_features + self.feature_period -
                     1) // self.feature_period
        full_mask = block_mask.repeat(n_repeats)[:n_features]
        return full_mask

    def _get_diagonal_indices(self, target_idx: int, n_features: int, device) -> torch.Tensor:
        if self.diagonal_mode == "last_lag_only":
            # Find index in the last block
            num_blocks = n_features // self.feature_period
            if num_blocks == 0:
                last_block_start = 0
            else:
                last_block_start = (num_blocks - 1) * self.feature_period

            local_idx = target_idx % self.feature_period
            return torch.tensor([last_block_start + local_idx], device=device)
        else:
            # All lags
            start_idx = target_idx % self.feature_period
            return torch.arange(start_idx, n_features, self.feature_period, device=device)

    def _solve_ridge_gram(self, XtX, Xty, y_val_gt, X_val):
        n_feats = XtX.shape[0]
        # Robust check: if no features selected, return None
        if n_feats == 0:
            return None, self.alphas[0]

        if XtX.dtype != torch.float64:
            XtX = XtX.double()
        if Xty.dtype != torch.float64:
            Xty = Xty.double()

        best_score = -float('inf')
        best_alpha = self.alphas[0]
        best_w = None
        I = torch.eye(n_feats, dtype=torch.float64, device=self.device)

        for alpha in self.alphas:
            try:
                L = torch.linalg.cholesky(XtX + alpha * I)
                w = torch.cholesky_solve(Xty, L)
            except RuntimeError:
                w = torch.linalg.lstsq(XtX + alpha * I, Xty).solution

            pred = X_val @ w.float()
            # Simple R2 validation
            ss_res = ((y_val_gt - pred) ** 2).sum(0)
            ss_tot = (y_val_gt ** 2).sum(0)
            r2 = (1.0 - ss_res / (ss_tot + 1e-6)).mean().item()

            if r2 > best_score:
                best_score = r2
                best_alpha = alpha
                best_w = w

        # Rescaling
        if self.enable_rescaling and best_w is not None:
            numer = (best_w * Xty).sum(dim=0)
            tmp = XtX @ best_w
            denom = (best_w * tmp).sum(dim=0) + 1e-10
            scalars = numer / denom
            best_w *= scalars.unsqueeze(0)

        return best_w, best_alpha

    def fit(self, X, y):
        if self.seed is not None:
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)

        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y)

        n_samples, n_features = X.shape
        if y.ndim == 1:
            y = y.unsqueeze(1)
        n_targets = y.shape[1]

        # 1. Centering
        X_mean = X.mean(dim=0, keepdim=True)
        y_mean = y.mean(dim=0, keepdim=True)

        # 2. Build Gram Matrices
        n_val = int(n_samples * self.val_fraction)
        perm = torch.randperm(n_samples, device='cpu')
        val_idx = perm[:n_val]
        is_val = torch.zeros(n_samples, dtype=torch.bool)
        is_val[val_idx] = True

        XtX_train = torch.zeros((n_features, n_features),
                                dtype=torch.float64, device=self.device)
        Xty_train = torch.zeros((n_features, n_targets),
                                dtype=torch.float64, device=self.device)
        XtX_full = torch.zeros((n_features, n_features),
                               dtype=torch.float64, device=self.device)
        Xty_full = torch.zeros((n_features, n_targets),
                               dtype=torch.float64, device=self.device)

        val_X_list, val_y_list = [], []

        for i in range(0, n_samples, self.chunk_size):
            end = min(i + self.chunk_size, n_samples)
            X_chunk = X[i:end].to(self.device, non_blocking=True).float()
            y_chunk = y[i:end].to(self.device, non_blocking=True).float()

            X_chunk.sub_(X_mean.to(self.device))
            y_chunk.sub_(y_mean.to(self.device))

            mask = is_val[i:end].to(self.device)

            term_XtX = (X_chunk.T @ X_chunk).double()
            term_Xty = (X_chunk.T @ y_chunk).double()
            XtX_full.add_(term_XtX)
            Xty_full.add_(term_Xty)

            X_tr = X_chunk[~mask]
            y_tr = y_chunk[~mask]
            if len(X_tr) > 0:
                XtX_train.add_((X_tr.T @ X_tr).double())
                Xty_train.add_((X_tr.T @ y_tr).double())

            X_v = X_chunk[mask]
            y_v = y_chunk[mask]
            if len(X_v) > 0:
                val_X_list.append(X_v)
                val_y_list.append(y_v)

            del X_chunk, y_chunk
            torch.cuda.empty_cache()

        X_val_gpu = torch.cat(val_X_list, dim=0)
        y_val_gpu = torch.cat(val_y_list, dim=0)
        del val_X_list, val_y_list

        self.coef_ = torch.zeros(
            (n_features, n_targets), dtype=torch.float32, device='cpu')

        # 3. Identify Regions/Targets
        base_mask = self._get_base_mask(n_features, self.device)
        base_indices = torch.nonzero(base_mask).squeeze(1)
        all_targets = torch.arange(n_targets, device=self.device)

        # Decide solver strategy
        # If excluding diagonal, we MUST solve iteratively
        force_iterative = self.exclude_diagonal or (
            self.add_diagonal and self.diagonal_mode == "last_lag_only")

        targets_inside = torch.tensor([], device=self.device, dtype=torch.long)
        targets_outside = torch.tensor(
            [], device=self.device, dtype=torch.long)

        if force_iterative:
            targets_outside = all_targets
        else:
            if self.add_diagonal:
                # If target covered by base_mask, block solve. Else iterative.
                is_covered = base_mask[:n_targets]
                targets_inside = all_targets[is_covered]
                targets_outside = all_targets[~is_covered]
            else:
                targets_inside = all_targets

        # --- A. Block Solve ---
        if len(targets_inside) > 0 and len(base_indices) > 0:
            XtX_sub = XtX_train[base_indices][:, base_indices]
            Xty_sub = Xty_train[base_indices][:, targets_inside]
            X_v_sub = X_val_gpu[:, base_indices]
            y_v_sub = y_val_gpu[:, targets_inside]

            w_block, best_alpha = self._solve_ridge_gram(
                XtX_sub, Xty_sub, y_v_sub, X_v_sub)

            if w_block is not None:
                XtX_f_sub = XtX_full[base_indices][:, base_indices]
                Xty_f_sub = Xty_full[base_indices][:, targets_inside]
                I = torch.eye(len(base_indices),
                              dtype=torch.float64, device=self.device)

                try:
                    L = torch.linalg.cholesky(XtX_f_sub + best_alpha * I)
                    w_final = torch.cholesky_solve(Xty_f_sub, L)
                except RuntimeError:
                    w_final = torch.linalg.lstsq(
                        XtX_f_sub + best_alpha * I, Xty_f_sub).solution

                if self.enable_rescaling:
                    numer = (w_final * Xty_f_sub).sum(0)
                    tmp = XtX_f_sub @ w_final
                    denom = (w_final * tmp).sum(0) + 1e-10
                    w_final *= (numer / denom).unsqueeze(0)

                r = base_indices.cpu().unsqueeze(1)
                c = targets_inside.cpu().unsqueeze(0)
                self.coef_[r, c] = w_final.detach().cpu().float()

        # --- B. Iterative Solve ---
        if len(targets_outside) > 0:
            for t in targets_outside:
                diag_indices = self._get_diagonal_indices(
                    t.item(), n_features, self.device)

                if self.exclude_diagonal:
                    # Logic: Region - Diag
                    # We want indices in base_indices that are NOT in diag_indices
                    mask = ~torch.isin(base_indices, diag_indices)
                    feat_subset = base_indices[mask]
                elif self.diagonal_mode == "last_lag_only":
                    # Logic: (Region - old_lags) + last_lag
                    all_lags = torch.arange(
                        t.item() % self.feature_period, n_features, self.feature_period, device=self.device)
                    old_lags = all_lags[:-1]
                    mask = ~torch.isin(base_indices, old_lags)
                    feat_subset = base_indices[mask]
                    feat_subset = torch.cat([feat_subset, diag_indices])
                else:
                    # Logic: Region + Diag
                    feat_subset = torch.cat([base_indices, diag_indices])

                feat_subset = torch.unique(feat_subset)
                feat_subset, _ = torch.sort(feat_subset)

                if len(feat_subset) == 0:
                    continue

                XtX_sub = XtX_train[feat_subset][:, feat_subset]
                Xty_sub = Xty_train[feat_subset][:, t:t+1]
                X_v_sub = X_val_gpu[:, feat_subset]
                y_v_sub = y_val_gpu[:, t:t+1]

                w_iter, best_alpha = self._solve_ridge_gram(
                    XtX_sub, Xty_sub, y_v_sub, X_v_sub)

                if w_iter is not None:
                    XtX_f_sub = XtX_full[feat_subset][:, feat_subset]
                    Xty_f_sub = Xty_full[feat_subset][:, t:t+1]
                    I = torch.eye(len(feat_subset),
                                  dtype=torch.float64, device=self.device)

                    try:
                        L = torch.linalg.cholesky(XtX_f_sub + best_alpha * I)
                        w_final = torch.cholesky_solve(Xty_f_sub, L)
                    except RuntimeError:
                        w_final = torch.linalg.lstsq(
                            XtX_f_sub + best_alpha * I, Xty_f_sub).solution

                    if self.enable_rescaling:
                        numer = (w_final * Xty_f_sub).sum(0)
                        tmp = XtX_f_sub @ w_final
                        denom = (w_final * tmp).sum(0) + 1e-10
                        w_final *= (numer / denom).unsqueeze(0)

                    self.coef_[feat_subset.cpu(), t.item(
                    )] = w_final.detach().cpu().float().flatten()

        # Final Cleanup
        # CAST TO FLOAT to ensure matching dtype with self.coef_ (float32)
        X_mean_cpu = X_mean.cpu().float()
        y_mean_cpu = y_mean.cpu().float()
        self.intercept_ = y_mean_cpu - X_mean_cpu @ self.coef_

        del XtX_full, Xty_full, XtX_train, Xty_train
        if self.device != "cpu":
            torch.cuda.empty_cache()

    def predict(self, X):
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        X = X.to(dtype=torch.float32, device="cpu")
        return (X @ self.coef_ + self.intercept_).numpy()


class RidgeExperimentsMetric(BaseMetric):
    def __init__(
        self,
        alpha_options: Optional[List[float]] = None,
        ceiling: Optional[float] = None,
    ):
        super().__init__(ceiling)
        self.alpha_options = alpha_options or [
            1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
            0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10
        ]

        # Configs for aligned datasets (features multiple of 1024)
        self.standard_configs = [
            ("diagonal_only", [], True, False, "all_lags"),
            ("v1_plus_diag", ["V1"], True, False, "all_lags"),
            ("v4_plus_diag", ["V4"], True, False, "all_lags"),
            ("it_plus_diag", ["IT"], True, False, "all_lags"),
            ("v1_v4_plus_diag", ["V1", "V4"], True, False, "all_lags"),
            ("v1_it_plus_diag", ["V1", "IT"], True, False, "all_lags"),
            ("v4_it_plus_diag", ["V4", "IT"], True, False, "all_lags"),
            ("all_neurons", ["ALL"], False, False, "all_lags"),
            ("diagonal_last_lag", [], True, False, "last_lag_only"),
            ("v1_plus_diag_last", ["V1"], True, False, "last_lag_only"),
            ("v4_plus_diag_last", ["V4"], True, False, "last_lag_only"),
            ("it_plus_diag_last", ["IT"], True, False, "last_lag_only"),
            ("v1_v4_plus_diag_last", ["V1", "V4"],
             True, False, "last_lag_only"),
            ("v1_it_plus_diag_last", ["V1", "IT"],
             True, False, "last_lag_only"),
            ("v4_it_plus_diag_last", ["V4", "IT"],
             True, False, "last_lag_only"),
            ("v1_v4_it_plus_diag_last", [
             "V1", "V4", "IT"], True, False, "last_lag_only"),
        ]

        # Configs for general datasets (features != 1024)
        self.general_configs = [
            ("all_neurons", ["ALL"], False, False, "all_lags"),
            ("diagonal_only", [], True, False, "all_lags"),
            ("all_except_diagonal", ["ALL"], False, True, "all_lags"),
        ]

        self.scoring_funcs = {
            "pearson": lambda y_t, y_p: np.array([pearson_correlation_scorer(y_t[:, i], y_p[:, i]) for i in range(y_t.shape[1])]),
            "r2": lambda y_t, y_p: np.array([r2_score(y_t[:, i], y_p[:, i]) for i in range(y_t.shape[1])]),
        }

    def compute_raw(self, source, target, test_source=None, test_target=None, stratify_on=None):
        if source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
        if test_source is not None and test_source.ndim > 2:
            test_source = test_source.reshape(test_source.shape[0], -1)

        n_features = source.shape[1]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        all_experiments_results = {}

        # DATASET DETECTION LOGIC
        # If n_features is a multiple of 1024, assume aligned structure.
        if n_features % 1024 == 0 and n_features > 0:
            configs = self.standard_configs
            period = 1024
            print(
                f"   [RidgeExperiments] Detected aligned dataset (features={n_features}). Using standard configs.")
        else:
            configs = self.general_configs
            period = n_features
            print(
                f"   [RidgeExperiments] Detected general dataset (features={n_features}). Using All/Diag/All-Except-Diag configs.")

        for exp_name, regions, add_diag, exclude_diag, diag_mode in configs:
            print(f"   [RidgeExperiments] Running: {exp_name} ...")

            def model_factory(r=regions, d=add_diag, ed=exclude_diag, m=diag_mode, p=period):
                return TorchAdaptiveRidgeCV(
                    alphas=self.alpha_options,
                    device=device,
                    active_regions=r,
                    add_diagonal=d,
                    exclude_diagonal=ed,
                    diagonal_mode=m,
                    feature_period=p
                )

            if test_source is not None:
                scores = run_eval(model_factory, source, target,
                                  test_source, test_target, self.scoring_funcs)
            else:
                scores = run_kfold_cv(
                    model_factory, source, target, self.scoring_funcs, stratify_on=stratify_on)
            all_experiments_results[exp_name] = scores

        return all_experiments_results

    def compute(self, source, target, test_source=None, test_target=None, stratify_on=None):
        raw_results_dict = self.compute_raw(
            source, target, test_source, test_target, stratify_on)
        processed_final = {}
        for exp_name, scores_dict in raw_results_dict.items():
            exp_processed = {}
            for key, value in scores_dict.items():
                if key in ['preds', 'gt', 'targets', 'coef', 'intercept'] or 'alpha' in key:
                    exp_processed[key] = value
                    continue
                ceiled_scores = self.apply_ceiling(value, key)
                if ceiled_scores.ndim > 1:
                    ceiled_median = np.median(ceiled_scores, axis=1)
                    unceiled_median = np.median(value, axis=1)
                else:
                    ceiled_median = ceiled_scores
                    unceiled_median = value
                final_ceiled = np.mean(ceiled_median)
                final_unceiled = np.mean(unceiled_median)
                exp_processed.update({
                    f"raw_{key}": value,
                    f"ceiled_{key}": ceiled_scores,
                    f"median_unceiled_{key}": unceiled_median,
                    f"median_ceiled_{key}": ceiled_median,
                    f"final_{key}": final_ceiled,
                    f"final_unceiled_{key}": final_unceiled,
                })
            processed_final[exp_name] = exp_processed
        return processed_final
