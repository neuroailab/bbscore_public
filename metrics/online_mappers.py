from typing import Optional, Dict, Any, List
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, ConstantLR, SequentialLR, ReduceLROnPlateau
from tqdm import tqdm
import itertools

from metrics.base_online import OnlineMetric
from extractor_wrapper_online import OnlineFeatureExtractor
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr

import wandb


# Import loss functions and calibrated probe
# These are imported here to avoid circular imports with the metrics package
def _import_loss_functions():
    """Lazy import of loss functions."""
    from .losses import pearson_correlation_loss, compute_scale_ratio, ccc_loss
    return pearson_correlation_loss, compute_scale_ratio, ccc_loss


def _import_calibrated_probe():
    """Lazy import of CalibratedLinearProbe."""
    from .utils import CalibratedLinearProbe
    return CalibratedLinearProbe


class OnlineLinearClassifier(OnlineMetric):
    def __init__(
        self,
        num_classes: int,
        input_feature_dim: int,
        lr_options: Optional[List[float]] = None,
        wd_options: Optional[List[float]] = None,
        n_epochs: int = 100,
        patience: int = 10,
        batch_size: int = 32,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        ceiling: Optional[np.ndarray] = None,
    ):
        super().__init__(
            num_classes=num_classes,
            input_feature_dim=input_feature_dim,
            internal_model_type="linear",
            lr_options=lr_options if lr_options else [1e-5, 1e-4, 1e-3],
            wd_options=wd_options if wd_options else [1e-5, 1e-4, 1e-3],
            n_epochs=n_epochs,
            patience=patience,
            batch_size=batch_size,
            device=device,
            ceiling=ceiling,
            task_type="classification",
        )

    def compute_raw(
        self,
        extractor: OnlineFeatureExtractor,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        return self.train_and_evaluate(extractor, train_dataloader, val_dataloader, test_dataloader)


class OnlineTransformerClassifier(OnlineMetric):
    def __init__(
        self,
        num_classes: int,
        input_feature_dim: int,  # This is D_fe from the feature extractor
        embed_dim: int = 256,   # Internal embedding dim for Transformer
        num_heads: int = 4,
        num_encoder_layers: int = 2,  # For AttentiveClassifier depth
        lr_options: Optional[List[float]] = None,
        wd_options: Optional[List[float]] = None,
        n_epochs: int = 50,
        patience: int = 10,
        batch_size: int = 32,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        ceiling: Optional[np.ndarray] = None,
        scheduler_type: str = "wsd",
        gradient_accumulation_steps: int = 1,
        use_mixed_precision: bool = True,
    ):
        internal_model_params = {
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_encoder_layers": num_encoder_layers
        }
        super().__init__(
            num_classes=num_classes,
            # Passed as input_dim to TransformerInternalModel
            input_feature_dim=input_feature_dim,
            internal_model_type="transformer",
            internal_model_params=internal_model_params,
            lr_options=lr_options if lr_options else [3e-4, 1e-3, 3e-3],
            wd_options=wd_options if wd_options else [0.01],
            n_epochs=n_epochs,
            patience=patience,
            batch_size=batch_size,
            device=device,
            ceiling=ceiling,
            task_type="classification",
            scheduler_type=scheduler_type,
            gradient_accumulation_steps=gradient_accumulation_steps,
            use_mixed_precision=use_mixed_precision,
        )

    def compute_raw(
        self,
        extractor: OnlineFeatureExtractor,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        # The transformer model expects sequential input, so the extractor's sequence_mode matters.
        # Ensure extractor.sequence_mode is "all" or that features are appropriately shaped.
        if extractor.sequence_mode == "last" or extractor.sequence_mode == "concatenate":
            print(f"Warning: OnlineTransformerClassifier is being used with extractor sequence_mode='{extractor.sequence_mode}'. "
                  "This might not be optimal as TransformerInternalModel expects sequential input (B, T, D). "
                  "The TransformerInternalModel will unsqueeze the time dimension if features are (B, D).")
        return self.train_and_evaluate(extractor, train_dataloader, val_dataloader, test_dataloader)


class OnlineTransformerRegressor(OnlineMetric):
    def __init__(
        self,
        input_feature_dim: int,
        output_dim: int = 1,  # Number of target variables for regression
        embed_dim: int = 256,
        num_heads: int = 12,
        num_encoder_layers: int = 2,
        lr_options: Optional[List[float]] = None,
        wd_options: Optional[List[float]] = None,
        n_epochs: int = 10,
        patience: int = 10,
        batch_size: int = 32,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        ceiling: Optional[np.ndarray] = None,
        # 'deterministic_scheduler', 'warmup_stable_decay', # Option for scheduler
        scheduler_type: str = 'wsd',
        gradient_accumulation_steps: int = 1,
    ):
        internal_model_params = {
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_encoder_layers": num_encoder_layers
        }
        super().__init__(
            num_classes=output_dim,  # For OnlineMetric's internal_output_dim logic
            input_feature_dim=input_feature_dim,
            internal_model_type="transformer",
            internal_model_params=internal_model_params,
            lr_options=lr_options if lr_options else [3e-4, 1e-3],
            wd_options=wd_options if wd_options else [1e-3, 1e-2],
            n_epochs=n_epochs,
            patience=patience,
            batch_size=batch_size,
            device=device,
            ceiling=ceiling,
            task_type="regression",
            scheduler_type=scheduler_type,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        # Override internal_output_dim for regression specifically
        self.internal_output_dim = output_dim

    def compute_raw(
        self,
        extractor: OnlineFeatureExtractor,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        if extractor.sequence_mode == "last" or extractor.sequence_mode == "concatenate":
            print(f"Warning: OnlineTransformerRegressor is being used with extractor sequence_mode='{extractor.sequence_mode}'. "
                  "TransformerInternalModel will unsqueeze the time dimension if features are (B, D).")
        return self.train_and_evaluate(extractor, train_dataloader, val_dataloader, test_dataloader)


class OnlineNeuralTransformerRegressor(OnlineMetric):
    def __init__(
        self,
        input_feature_dim: int,
        output_dim: int = 1,  # Number of target variables for regression
        embed_dim: int = 252,
        num_heads: int = 12,
        num_encoder_layers: int = 2,
        lr_options: Optional[List[float]] = None,
        wd_options: Optional[List[float]] = None,
        n_epochs: int = 10,
        patience: int = 10,
        batch_size: int = 32,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        ceiling: Optional[np.ndarray] = None,
        # 'deterministic_scheduler', 'warmup_stable_decay', # Option for scheduler
        scheduler_type: str = 'wsd',
        gradient_accumulation_steps: int = 1,
    ):
        internal_model_params = {
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_encoder_layers": num_encoder_layers
        }
        super().__init__(
            num_classes=output_dim,  # For OnlineMetric's internal_output_dim logic
            input_feature_dim=input_feature_dim,
            internal_model_type="transformer",
            internal_model_params=internal_model_params,
            lr_options=lr_options if lr_options else [3e-4, 1e-3],
            wd_options=wd_options if wd_options else [1e-3, 1e-2],
            n_epochs=n_epochs,
            patience=patience,
            batch_size=batch_size,
            device=device,
            ceiling=ceiling,
            task_type="regression",
            scheduler_type=scheduler_type,
            feature_normalization="none",
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        # Override internal_output_dim for regression specifically
        self.internal_output_dim = output_dim
        self._mean = None
        self._std = None

    @torch.no_grad()
    def _precompute_normalization_stats(self, extractor, dataloader):
        """
        Computes mean and std for feature normalization in a single pass over the training set.
        """
        n = 0
        mean = None
        M2 = None

        print("Pre-computing global normalization stats...")
        # Ensure model is in eval mode for extraction
        extractor.model.eval()

        for batch_data, _ in tqdm(dataloader, desc="Calculating Norm Stats"):
            # Extract features
            if isinstance(batch_data, dict):
                feats = extractor.extract_features_for_batch(batch_data)
            else:
                feats = extractor.extract_features_for_batch(
                    batch_data.to(self.device))

            # Flatten time dimension if present: (B, T, D) -> (B*T, D) for statistics
            X = feats.reshape(-1, feats.shape[-1]).float()

            # Per-batch stats
            m = X.shape[0]
            batch_mean = X.mean(dim=0)
            # Sum of squared deviations (M2) inside the batch
            batch_M2 = ((X - batch_mean) ** 2).sum(dim=0)

            if mean is None:
                mean = batch_mean.clone()
                M2 = batch_M2.clone()
                n = m
                continue

            # Merge running stats with batch stats (Welford's / Chan's algorithm)
            delta = batch_mean - mean
            new_n = n + m
            mean = mean + delta * (m / new_n)
            M2 = M2 + batch_M2 + delta.pow(2) * (n * m / new_n)
            n = new_n

        # Finalize Variance and Std
        var = M2 / max(n - 1, 1)
        std = var.sqrt()
        # Units with no spread on the training set are only centred
        # (as sklearn's StandardScaler does), so held-out values stay finite.
        std[std < 10 * torch.finfo(std.dtype).eps] = 1.0

        self._mean = mean.to(self.device)
        self._std = std.to(self.device)
        print("Normalization stats computed.")

    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """Override base normalization to use the precomputed global stats."""
        if self._mean is not None and self._std is not None:
            # Broadcasting works for (B, D) and (B, T, D) because mean/std are (D,)
            return (features - self._mean) / self._std
        return features

    def compute_raw(self, extractor, train_dataloader, val_dataloader=None, test_dataloader=None):
        # 1. Run the pre-computation pass
        self._precompute_normalization_stats(extractor, train_dataloader)

        # 2. Run the standard training loop
        return self.train_and_evaluate(extractor, train_dataloader, val_dataloader, test_dataloader)


class OnlineLinearRegressor(OnlineMetric):
    def __init__(
        self,
        input_feature_dim: int,
        num_classes: int = 0,
        output_dim: int = 1,
        lr_options: Optional[List[float]] = None,
        wd_options: Optional[List[float]] = None,
        n_epochs: int = 100,
        patience: int = 5,
        batch_size: int = 32,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        ceiling: Optional[np.ndarray] = None,
        # 'deterministic_scheduler', 'warmup_stable_decay', 'warmup_cosine' # Option for scheduler
        scheduler_type: str = 'warmup_cosine',
        correlation_weight: float = 0.5,
        loss_type: str = 'mse',
        use_calibration: bool = False,
        use_posthoc_scale: bool = False,
        optimizer_type: str = 'sgd',
        momentum: float = 0.0,
    ):
        """
        Online Linear Ridge Regressor with L2 regularization.

        Args:
            input_feature_dim: Dimensionality of input features
            num_classes: Unused for regression, kept for compatibility
            output_dim: Number of target variables for regression
            lr_options: Learning rates to try in grid search.
            wd_options: If provided, overrides the default weight_decay.
            n_epochs: Maximum number of training epochs.
            patience: Early stopping patience.
            batch_size: Batch size for training.
            device: Device to use ('cuda' or 'cpu').
            ceiling: Optional ceiling values for normalized metrics.
            scheduler_type: Type of LR scheduler to use. Options:
                            'reduce_on_plateau': Adaptive LR based on validation score.
                            'warmup_stable_decay': Pre-defined schedule with warmup, stable, and decay phases.
                            'warmup_cosine': Warmup + cosine annealing (recommended for adamw).
            correlation_weight: Weight for correlation/CCC loss in combined/ccc_mse modes (default: 0.5).
            loss_type: Loss function type (default: 'mse'). Options:
                       'mse': Mean squared error only
                       'correlation': Pearson correlation only (1 - corr)
                       'combined': (1-w)*MSE + w*(1-corr) - prone to scale collapse
                       'ccc': Concordance Correlation Coefficient (RECOMMENDED) - handles scale naturally
                       'ccc_mse': (1-w)*MSE + w*(1-CCC) - CCC with MSE for absolute error
            use_calibration: Whether to use learnable per-neuron scale/bias (default: False).
            use_posthoc_scale: Whether to apply post-hoc scale recovery (default: False).
            optimizer_type: 'sgd' (legacy) or 'adamw'.
                           AdamW uses decoupled weight decay, disables L2-in-loss.
        """
        self.alpha = [0, 0.05, 0.1]
        self._mean, self._std = None, None
        self.correlation_weight = correlation_weight
        self.use_posthoc_scale = use_posthoc_scale
        self._posthoc_scale = None
        self.optimizer_type = optimizer_type.lower()
        self.momentum = momentum

        # AdamW: use native decoupled weight decay, no L2 in loss
        # SGD/LBFGS: use L2 in loss (LBFGS doesn't support weight_decay natively)
        if self.optimizer_type == 'adamw':
            self.use_l2_in_loss = False
        else:
            self.use_l2_in_loss = True

        # Validate loss type
        valid_loss_types = ['mse', 'correlation', 'combined', 'ccc', 'ccc_mse']
        if loss_type not in valid_loss_types:
            raise ValueError(
                f"Invalid loss_type: {loss_type}. Choose from {valid_loss_types}")
        self.loss_type = loss_type
        self.use_calibration = use_calibration

        # For adamw, default to warmup_cosine if user didn't explicitly set scheduler
        valid_schedulers = ['reduce_on_plateau', 'warmup_stable_decay',
                            'deterministic_scheduler', 'warmup_cosine']
        if scheduler_type not in valid_schedulers:
            raise ValueError(
                f"Invalid scheduler_type: {scheduler_type}. Choose from {valid_schedulers}.")
        self.scheduler_type = scheduler_type

        effective_lr_options = lr_options if lr_options else [1e-3, 1e-4]
        effective_wd_options = wd_options if wd_options else [
            2 * alpha for alpha in self.alpha]

        self.internal_model_type = "linear"

        super().__init__(
            num_classes=output_dim,
            input_feature_dim=input_feature_dim,
            internal_model_type="linear",
            lr_options=effective_lr_options,
            wd_options=effective_wd_options,
            n_epochs=n_epochs,
            patience=patience,
            batch_size=batch_size,
            device=device,
            ceiling=ceiling,
            task_type="regression",
            scheduler_type=scheduler_type,
        )
        self.internal_output_dim = output_dim

        # LBFGS is incompatible with mixed precision (must be after super().__init__)
        if self.optimizer_type == 'lbfgs':
            self.use_mixed_precision = False

    def _get_internal_model(self) -> nn.Module:
        """Override to use CalibratedLinearProbe when use_calibration is True."""
        if self.use_calibration:
            CalibratedLinearProbe = _import_calibrated_probe()
            model = CalibratedLinearProbe(
                self.input_feature_dim,
                self.internal_output_dim,
                use_calibration=True
            )
        else:
            # Use the default linear model from parent
            from metrics.utils import LinearInternalModel
            model = LinearInternalModel(
                self.input_feature_dim, self.internal_output_dim)
        return model.to(self.device)

    @torch.no_grad()
    def _precompute_normalization_stats(self, extractor, dataloader):
        """
        Computes mean and std for feature normalization in a single pass.
        """
        n = 0
        mean = None
        M2 = None

        for batch_data, _ in tqdm(dataloader, desc="Pre-computing normalization stats"):
            feats = (extractor.extract_features_for_batch(batch_data)
                     if isinstance(batch_data, dict)
                     else extractor.extract_features_for_batch(batch_data.to(self.device)))
            # (M, D), where M=B*T
            X = feats.reshape(-1, feats.shape[-1]).float()

            # Per-batch stats
            m = X.shape[0]
            batch_mean = X.mean(dim=0)
            # Sum of squared deviations (M2) inside the batch
            batch_M2 = ((X - batch_mean) ** 2).sum(dim=0)

            if mean is None:
                mean = batch_mean.clone()
                M2 = batch_M2.clone()
                n = m
                continue

            # Merge running stats with batch stats (Chan et al. / parallel Welford)
            delta = batch_mean - mean
            new_n = n + m
            mean = mean + delta * (m / new_n)
            M2 = M2 + batch_M2 + delta.pow(2) * (n * m / new_n)
            n = new_n

        var = M2 / max(n - 1, 1)
        std = var.sqrt()
        # Units with no spread on the training set are only centred
        # (as sklearn's StandardScaler does), so held-out values stay finite.
        std[std < 10 * torch.finfo(std.dtype).eps] = 1.0
        self._mean, self._std = mean, std

    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        if self._mean is not None and self._std is not None:
            return (features - self._mean) / self._std
        return features

    @torch.no_grad()
    def _precompute_label_normalization_stats(self, dataloader):
        """
        Computes mean and std for label normalization in a single pass.
        This stabilizes SGD training by normalizing targets to ~N(0,1).
        """
        n = 0
        mean = None
        M2 = None

        for _, batch_labels in tqdm(dataloader, desc="Pre-computing label normalization stats"):
            if isinstance(batch_labels, tuple):
                labels = batch_labels[1] if len(
                    batch_labels) > 1 else batch_labels[0]
            else:
                labels = batch_labels
            labels = labels.to(self.device).float()

            # Handle different label shapes
            if labels.ndim == 1:
                labels = labels.unsqueeze(1)
            elif labels.ndim == 3:
                N, T, D = labels.shape
                labels = labels.reshape(N * T, D)

            m = labels.shape[0]
            batch_mean = labels.mean(dim=0)
            batch_M2 = ((labels - batch_mean) ** 2).sum(dim=0)

            if mean is None:
                mean = batch_mean.clone()
                M2 = batch_M2.clone()
                n = m
                continue

            delta = batch_mean - mean
            new_n = n + m
            mean = mean + delta * (m / new_n)
            M2 = M2 + batch_M2 + delta.pow(2) * (n * m / new_n)
            n = new_n

        var = M2 / max(n - 1, 1)
        std = var.sqrt().clamp_min(1e-8)
        self._label_mean, self._label_std = mean, std

    def _normalize_labels(self, labels: torch.Tensor) -> torch.Tensor:
        """Normalize labels to zero mean, unit variance."""
        if self._label_mean is not None and self._label_std is not None:
            return (labels - self._label_mean) / self._label_std
        return labels

    def _denormalize_predictions(self, predictions: torch.Tensor) -> torch.Tensor:
        """Denormalize predictions back to original scale."""
        if self._label_mean is not None and self._label_std is not None:
            return predictions * self._label_std + self._label_mean
        return predictions

    def _apply_posthoc_scale(self, predictions: torch.Tensor) -> torch.Tensor:
        """Apply post-hoc scale correction to match sklearn ridge solution.

        This rescales each neuron's predictions to have the correct scale relative to targets.
        The scale factor is computed as: scale = cov(pred, target) / var(pred)
        This is equivalent to the optimal least-squares scaling that minimizes MSE.
        """
        if self._posthoc_scale is not None:
            # Scale is (D,) tensor, predictions are (N, D)
            # Center predictions, scale, then re-center to target mean
            pred_centered = predictions - self._posthoc_pred_mean
            scaled = pred_centered * self._posthoc_scale
            return scaled + self._posthoc_target_mean
        return predictions

    @torch.no_grad()
    def _compute_posthoc_scale(self, extractor, dataloader, model):
        """Compute optimal per-neuron scale factors from validation data.

        Uses the formula: scale = cov(pred, target) / var(pred)
        This ensures predictions have the correct variance to match targets,
        closing the gap between SGD ridge and sklearn's closed-form solution.
        """
        model.eval()
        all_preds = []
        all_targets = []

        for batch_data, batch_labels_raw in dataloader:
            labels_raw = self._unpack_labels(batch_labels_raw)

            if isinstance(batch_data, dict):
                features = extractor.extract_features_for_batch(batch_data)
            else:
                features = extractor.extract_features_for_batch(
                    batch_data.to(self.device))
            features = self._normalize_features(features)
            # Ensure features match model dtype (fixes Half/Float mismatch from autocast)
            features = features.float()
            outputs = model(features)
            outputs_denorm = self._denormalize_predictions(outputs)

            all_preds.append(outputs_denorm.cpu())
            all_targets.append(labels_raw.cpu())

        preds = torch.cat(all_preds, dim=0)  # (N, D)
        targets = torch.cat(all_targets, dim=0)  # (N, D)

        # Compute per-neuron statistics
        pred_mean = preds.mean(dim=0)  # (D,)
        target_mean = targets.mean(dim=0)  # (D,)

        pred_centered = preds - pred_mean
        target_centered = targets - target_mean

        # Covariance and variance (per neuron)
        cov = (pred_centered * target_centered).mean(dim=0)  # (D,)
        pred_var = pred_centered.var(dim=0, unbiased=False)  # (D,)

        # Optimal scale: cov(pred, target) / var(pred)
        # Clamp to avoid division by zero and extreme scales
        scale = cov / (pred_var + 1e-8)
        scale = torch.clamp(scale, 0.1, 10.0)  # Reasonable bounds

        self._posthoc_scale = scale.to(self.device)
        self._posthoc_pred_mean = pred_mean.to(self.device)
        self._posthoc_target_mean = target_mean.to(self.device)

        # Log scale statistics
        print(f"Post-hoc scale recovery: mean={scale.mean():.3f}, median={scale.median():.3f}, "
              f"min={scale.min():.3f}, max={scale.max():.3f}")

    def train_and_evaluate(
        self,
        extractor: 'OnlineFeatureExtractor',
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
        scheduler_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Train and evaluate Ridge regression model with a choice of LR scheduler.

        Args:
            extractor: The feature extractor model.
            train_dataloader: DataLoader for the training set.
            val_dataloader: DataLoader for the validation set.
            test_dataloader: DataLoader for the test set.
            scheduler_type: If provided, overrides the default scheduler for this run.

        Returns:
            A dictionary containing final evaluation scores and model details.
        """
        # Lazy import of loss functions to avoid circular imports
        pearson_correlation_loss, compute_scale_ratio, ccc_loss = _import_loss_functions()

        active_scheduler_type = scheduler_type if scheduler_type is not None else self.scheduler_type

        data_sample, labels_tensor = next(iter(train_dataloader))
        if isinstance(labels_tensor, tuple):
            labels_tensor = labels_tensor[1] if len(
                labels_tensor) > 1 else labels_tensor[0]
        self.internal_output_dim = labels_tensor.shape[-1] if labels_tensor.ndim > 1 else 1

        current_train_loader = train_dataloader
        val_loader_internal = val_dataloader

        # Initialize normalization stats
        self._label_mean, self._label_std = None, None

        if self.internal_model_type != "attention":
            self._precompute_normalization_stats(
                extractor, current_train_loader)

        # Precompute label normalization stats (stabilizes SGD training)
        self._precompute_label_normalization_stats(current_train_loader)

        param_grid = list(itertools.product(self.lr_options, self.wd_options))

        grid_search_bar = tqdm(param_grid, desc="Grid Search Hyperparameters")
        for lr, wd in grid_search_bar:
            grid_search_bar.set_postfix({"lr": lr, "wd": wd})

            internal_model = self._get_internal_model()
            internal_model = nn.DataParallel(internal_model)

            # Create optimizer based on optimizer_type
            optimizer_type = getattr(self, 'optimizer_type', 'sgd')
            if optimizer_type == 'adamw':
                # AdamW: decoupled weight decay, no L2-in-loss
                optimizer = optim.AdamW(
                    internal_model.parameters(),
                    lr=lr,
                    weight_decay=wd,
                    betas=(0.9, 0.999),
                    eps=1e-8,
                )
                current_l2_alpha = 0.0
            elif optimizer_type == 'lbfgs':
                # LBFGS: quasi-Newton, handles step size via line search
                # L2 regularization must be in loss (no native weight_decay)
                optimizer = optim.LBFGS(
                    internal_model.parameters(),
                    lr=lr,
                    max_iter=20,
                    history_size=10,
                    line_search_fn='strong_wolfe',
                )
                current_l2_alpha = wd
            else:
                # SGD with optional momentum
                optimizer_wd = 0.0 if self.use_l2_in_loss else wd
                optimizer = optim.SGD(
                    internal_model.parameters(),
                    lr=lr,
                    weight_decay=optimizer_wd,
                    momentum=self.momentum,
                    nesterov=self.momentum > 0,
                )
                current_l2_alpha = wd if self.use_l2_in_loss else 0.0

            # LBFGS uses line search internally; force reduce_on_plateau
            if optimizer_type == 'lbfgs':
                active_scheduler_type = 'reduce_on_plateau'

            if active_scheduler_type == 'reduce_on_plateau':
                # AdamW: gentler LR reduction (0.5x); SGD: aggressive (0.1x)
                plateau_factor = 0.5 if optimizer_type == 'adamw' else 0.1
                scheduler = ReduceLROnPlateau(
                    optimizer, mode='max', factor=plateau_factor, patience=5)
            elif active_scheduler_type == 'deterministic_scheduler':
                total_steps = self.n_epochs * len(train_dataloader)
                scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps
                )
            elif active_scheduler_type == 'warmup_stable_decay':
                total_steps = self.n_epochs * len(current_train_loader)
                warmup_steps = len(current_train_loader)
                decay_steps = len(current_train_loader) * 5
                stable_steps = total_steps - warmup_steps - decay_steps
                if stable_steps < 0:
                    raise ValueError(
                        "Total steps are too small for the Warmup-Stable-Decay schedule.")
                warmup_sched = LinearLR(optimizer, start_factor=min(
                    1e-6, 1e-2 / (lr * 1000)), end_factor=1.0, total_iters=warmup_steps)
                stable_sched = ConstantLR(
                    optimizer, factor=1.0, total_iters=stable_steps)
                decay_sched = LinearLR(
                    optimizer, start_factor=1.0, end_factor=0.0, total_iters=decay_steps)
                scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, stable_sched, decay_sched], milestones=[
                                         warmup_steps, warmup_steps + stable_steps])
            elif active_scheduler_type == 'warmup_cosine':
                # Warmup for 5 epochs, then cosine decay to near-zero
                total_steps = self.n_epochs * len(current_train_loader)
                warmup_steps = 5 * len(current_train_loader)  # 5 epochs warmup
                cosine_steps = total_steps - warmup_steps
                warmup_sched = LinearLR(
                    optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
                cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=cosine_steps, eta_min=1e-6)
                scheduler = SequentialLR(optimizer, schedulers=[
                                         warmup_sched, cosine_sched], milestones=[warmup_steps])
            else:
                raise ValueError(
                    f"Unknown scheduler_type: {active_scheduler_type}")

            scaler = torch.amp.GradScaler(
                'cuda') if self.use_mixed_precision else None
            current_best_val_epoch_score = (-1) * float('inf')
            current_best_model_state_epoch = None
            epochs_no_improve = 0

            opt_label = optimizer_type.upper()
            epoch_bar = tqdm(range(
                self.n_epochs), desc=f"Training {opt_label} (lr={lr}, wd={wd})", leave=False)
            for epoch in epoch_bar:
                internal_model.train()
                total_train_loss = 0.0
                train_preds, train_true = [], []

                batch_bar = tqdm(
                    current_train_loader, desc=f"Epoch {epoch+1}/{self.n_epochs}", leave=False)
                for batch_idx, (batch_data, batch_labels_raw) in enumerate(batch_bar):
                    optimizer.zero_grad()
                    labels_raw = self._unpack_labels(batch_labels_raw)
                    labels = self._normalize_labels(
                        labels_raw)  # Normalize for training

                    if self.use_mixed_precision:
                        with torch.amp.autocast('cuda'):
                            if isinstance(batch_data, dict):
                                features = extractor.extract_features_for_batch(
                                    batch_data)
                            else:
                                features = extractor.extract_features_for_batch(
                                    batch_data.to(self.device))
                            features = self._normalize_features(features)
                            outputs = internal_model(features)
                            outputs = torch.clamp(outputs, -10.0, +10.0)
                            mse_loss = nn.functional.mse_loss(outputs, labels)
                            # Compute loss based on loss_type
                            if self.loss_type == 'mse':
                                loss = mse_loss
                            elif self.loss_type == 'correlation':
                                loss = pearson_correlation_loss(
                                    outputs, labels)
                            elif self.loss_type == 'ccc':
                                loss = ccc_loss(outputs, labels)
                            elif self.loss_type == 'ccc_mse':
                                ccc_loss_val = ccc_loss(outputs, labels)
                                loss = (1 - self.correlation_weight) * mse_loss + \
                                    self.correlation_weight * ccc_loss_val
                            else:  # combined
                                corr_loss = pearson_correlation_loss(
                                    outputs, labels)
                                loss = (1 - self.correlation_weight) * \
                                    mse_loss + self.correlation_weight * corr_loss

                            # Add true L2 regularization to loss (SGD only)
                            if self.use_l2_in_loss and current_l2_alpha > 0:
                                l2_reg = 0.0
                                for param in internal_model.parameters():
                                    l2_reg = l2_reg + torch.sum(param ** 2)
                                loss = loss + current_l2_alpha * l2_reg

                            loss = self._stabilize_loss(loss)
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            internal_model.parameters(), max_norm=self.gradient_clip_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        if isinstance(batch_data, dict):
                            features = extractor.extract_features_for_batch(
                                batch_data)
                        else:
                            features = extractor.extract_features_for_batch(
                                batch_data.to(self.device))
                        features = self._normalize_features(features)
                        features = features.float()

                        if optimizer_type == 'lbfgs':
                            # LBFGS requires a closure that recomputes forward/loss
                            lbfgs_cache = {}

                            def closure():
                                optimizer.zero_grad()
                                out = internal_model(features)
                                out = torch.clamp(out, -10.0, +10.0)
                                mse_l = nn.functional.mse_loss(out, labels)
                                if self.loss_type == 'mse':
                                    l = mse_l
                                elif self.loss_type == 'correlation':
                                    l = pearson_correlation_loss(out, labels)
                                elif self.loss_type == 'ccc':
                                    l = ccc_loss(out, labels)
                                elif self.loss_type == 'ccc_mse':
                                    ccc_l = ccc_loss(out, labels)
                                    l = (1 - self.correlation_weight) * mse_l + \
                                        self.correlation_weight * ccc_l
                                else:  # combined
                                    corr_l = pearson_correlation_loss(
                                        out, labels)
                                    l = (1 - self.correlation_weight) * \
                                        mse_l + self.correlation_weight * corr_l
                                # L2 regularization in loss (LBFGS has no weight_decay)
                                if current_l2_alpha > 0:
                                    l2_reg = 0.0
                                    for param in internal_model.parameters():
                                        l2_reg = l2_reg + torch.sum(param ** 2)
                                    l = l + current_l2_alpha * l2_reg
                                l = self._stabilize_loss(l)
                                l.backward()
                                torch.nn.utils.clip_grad_norm_(
                                    internal_model.parameters(), max_norm=self.gradient_clip_norm)
                                lbfgs_cache['loss'] = l
                                lbfgs_cache['outputs'] = out.detach()
                                return l

                            optimizer.step(closure)
                            loss = lbfgs_cache['loss']
                            outputs = lbfgs_cache['outputs']
                        else:
                            outputs = internal_model(features)
                            outputs = torch.clamp(outputs, -10.0, +10.0)
                            mse_loss = nn.functional.mse_loss(outputs, labels)
                            # Compute loss based on loss_type
                            if self.loss_type == 'mse':
                                loss = mse_loss
                            elif self.loss_type == 'correlation':
                                loss = pearson_correlation_loss(
                                    outputs, labels)
                            elif self.loss_type == 'ccc':
                                loss = ccc_loss(outputs, labels)
                            elif self.loss_type == 'ccc_mse':
                                ccc_loss_val = ccc_loss(outputs, labels)
                                loss = (1 - self.correlation_weight) * mse_loss + \
                                    self.correlation_weight * ccc_loss_val
                            else:  # combined
                                corr_loss = pearson_correlation_loss(
                                    outputs, labels)
                                loss = (1 - self.correlation_weight) * \
                                    mse_loss + self.correlation_weight * corr_loss

                            # Add true L2 regularization to loss
                            if self.use_l2_in_loss and current_l2_alpha > 0:
                                l2_reg = 0.0
                                for param in internal_model.parameters():
                                    l2_reg = l2_reg + torch.sum(param ** 2)
                                loss = loss + current_l2_alpha * l2_reg

                            loss = self._stabilize_loss(loss)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(
                                internal_model.parameters(), max_norm=self.gradient_clip_norm)
                            optimizer.step()

                    if not active_scheduler_type == 'reduce_on_plateau':
                        scheduler.step()

                    total_train_loss += loss.item()
                    # Denormalize predictions for metrics
                    outputs_denorm = self._denormalize_predictions(outputs)
                    train_preds.append(outputs_denorm.detach().cpu())
                    train_true.append(labels_raw.detach().cpu())
                    batch_mse = nn.functional.mse_loss(outputs, labels).item()

                    # Compute scale ratio for monitoring
                    with torch.no_grad():
                        scale_ratio = compute_scale_ratio(
                            outputs, labels).item()

                    batch_bar.set_postfix(
                        {"batch_mse": f"{batch_mse:.4f}", "loss": f"{loss.item():.4f}", "scale_ratio": f"{scale_ratio:.3f}"})

                    if wandb.run:
                        log_dict = {
                            "train/loss":   loss.item(),
                            "train/mse": batch_mse,
                            "train/scale_ratio": scale_ratio,
                            "train/lr":            optimizer.param_groups[0]['lr'] if optimizer_type == 'lbfgs' else scheduler.get_last_lr()[0],
                            "train/epoch":         epoch,
                            "train/batch_idx":     batch_idx,
                            "train/grid_lr":       lr,
                            "train/grid_wd":       wd,
                            "train/loss_type": self.loss_type,
                            "train/optimizer": optimizer_type,
                        }
                        # Log component losses for debugging
                        if self.loss_type in ['correlation', 'combined']:
                            log_dict["train/corr_loss"] = pearson_correlation_loss(
                                outputs, labels).item()
                        if self.loss_type in ['ccc', 'ccc_mse']:
                            log_dict["train/ccc_loss"] = ccc_loss(
                                outputs, labels).item()
                        wandb.log(log_dict, step=getattr(
                            self, "global_step", 0))
                        self.global_step = getattr(self, "global_step", 0) + 1

                avg_train_loss = total_train_loss / len(current_train_loader)
                train_preds_all = torch.cat(train_preds)
                train_true_all = torch.cat(train_true)
                train_mse = mean_squared_error(
                    train_true_all.numpy(), train_preds_all.numpy())
                train_score = self._calculate_validation_score(
                    train_true_all, train_preds_all)
                # Extract correlation (train_score may be tuple for regression)
                train_corr = train_score[0] if isinstance(
                    train_score, tuple) else train_score

                if wandb.run:
                    wandb.log({
                        "train/median_pearson": train_corr,
                    }, step=getattr(self, "global_step", 0))

                internal_model.eval()

                val_preds, val_true = [], []
                with torch.no_grad():
                    val_bar = tqdm(
                        val_loader_internal, desc=f"Epoch {epoch+1} Validation", leave=False)
                    for val_batch_data, val_batch_labels_raw in val_bar:
                        labels_raw = self._unpack_labels(val_batch_labels_raw)
                        if self.use_mixed_precision:
                            with torch.amp.autocast('cuda'):
                                if isinstance(val_batch_data, dict):
                                    features = extractor.extract_features_for_batch(
                                        val_batch_data)
                                else:
                                    features = extractor.extract_features_for_batch(
                                        val_batch_data.to(self.device))
                                features = self._normalize_features(features)
                                outputs = internal_model(features)
                        else:
                            if isinstance(val_batch_data, dict):
                                features = extractor.extract_features_for_batch(
                                    val_batch_data)
                            else:
                                features = extractor.extract_features_for_batch(
                                    val_batch_data.to(self.device))
                            features = self._normalize_features(features)
                            features = features.float()
                            outputs = internal_model(features)
                        # Denormalize predictions for metrics
                        outputs_denorm = self._denormalize_predictions(outputs)
                        val_true.append(labels_raw.cpu())
                        val_preds.append(outputs_denorm.cpu())

                val_preds_all = torch.cat(val_preds)
                val_true_all = torch.cat(val_true)
                val_mse = nn.functional.mse_loss(
                    val_preds_all, val_true_all).item()
                val_score = self._calculate_validation_score(
                    val_true_all, val_preds_all)

                # Extract correlation for scheduler and comparisons (val_score may be tuple for regression)
                val_corr = val_score[0] if isinstance(
                    val_score, tuple) else val_score

                if active_scheduler_type == 'reduce_on_plateau':
                    scheduler.step(val_corr)

                epoch_bar.set_postfix({"train_mse": f"{train_mse:.5f}", "val_mse": f"{val_mse:.5f}",
                                      "train_corr": f"{train_corr:.5f}", "val_corr": f"{val_corr:.5f}"})

                if wandb.run:
                    wandb.log({
                        "val/mse": val_mse,
                    }, step=getattr(self, "global_step", 0))

                if val_corr > current_best_val_epoch_score:
                    current_best_val_epoch_score = val_corr
                    current_best_model_state_epoch = internal_model.module.state_dict()
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if epochs_no_improve >= self.patience:
                    break

            if current_best_val_epoch_score > self.best_val_score:
                self.best_val_score = current_best_val_epoch_score
                self.best_internal_model_state = current_best_model_state_epoch
                self.best_hyperparams = {
                    "lr": lr, "wd": wd, "alpha": self.alpha, "scheduler": active_scheduler_type,
                    "optimizer": optimizer_type}

        grid_search_bar.close()

        final_scores = {}
        if test_dataloader and self.best_internal_model_state:
            best_model = self._get_internal_model()
            best_model.load_state_dict(self.best_internal_model_state)
            best_model = nn.DataParallel(best_model)
            best_model.eval()

            if self.feature_normalizer is not None:
                self.feature_normalizer.eval()

            # Compute post-hoc scale factors from validation data to match sklearn ridge
            if self.use_posthoc_scale and val_loader_internal is not None:
                print("Computing post-hoc scale factors from validation data...")
                self._compute_posthoc_scale(
                    extractor, val_loader_internal, best_model)

            test_preds_all, test_true_all = [], []
            with torch.no_grad():
                test_batch_bar = tqdm(
                    test_dataloader, desc="Evaluating on Test Set", leave=False)
                for test_batch_data, test_batch_labels_raw in test_batch_bar:
                    labels_raw = self._unpack_labels(test_batch_labels_raw)
                    if self.use_mixed_precision:
                        with torch.amp.autocast('cuda'):
                            if isinstance(test_batch_data, dict):
                                features = extractor.extract_features_for_batch(
                                    test_batch_data)
                            else:
                                features = extractor.extract_features_for_batch(
                                    test_batch_data.to(self.device))
                            features = self._normalize_features(features)
                            outputs = best_model(features)
                    else:
                        if isinstance(test_batch_data, dict):
                            features = extractor.extract_features_for_batch(
                                test_batch_data)
                        else:
                            features = extractor.extract_features_for_batch(
                                test_batch_data.to(self.device))
                        features = self._normalize_features(features)
                        features = features.float()
                        outputs = best_model(features)
                    # Denormalize predictions for metrics
                    outputs_denorm = self._denormalize_predictions(outputs)
                    # Apply post-hoc scale correction to match sklearn ridge
                    if self.use_posthoc_scale:
                        outputs_denorm = self._apply_posthoc_scale(
                            outputs_denorm)
                    test_preds_all.append(outputs_denorm.cpu())
                    test_true_all.append(labels_raw.cpu())

            test_preds_all = torch.cat(test_preds_all)
            test_true_all = torch.cat(test_true_all)
            final_scores.update(self._calculate_final_scores(
                test_true_all, test_preds_all))
            final_scores['preds'] = test_preds_all.numpy()
            final_scores['gt'] = test_true_all.numpy()
            final_scores['use_posthoc_scale'] = self.use_posthoc_scale

        final_scores['best_hyperparams'] = self.best_hyperparams
        final_scores['best_val_score_during_grid_search'] = self.best_val_score
        return final_scores

    def compute_raw(
        self,
        extractor: 'OnlineFeatureExtractor',
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """
        Compute raw scores using Ridge regression.
        """
        return self.train_and_evaluate(
            extractor, train_dataloader, val_dataloader, test_dataloader
        )


class OnlineClosedFormRidge(OnlineMetric):
    """
    Online Ridge Regressor using closed-form solution.

    This accumulates X'X and X'y incrementally over batches, then solves
    the closed-form ridge equation: w = (X'X + αI)⁻¹X'y

    This matches sklearn's RidgeCV exactly and avoids the scale collapse
    issues of SGD with weight decay.
    """

    def __init__(
        self,
        input_feature_dim: int,
        num_classes: int = 0,
        output_dim: int = 1,
        alpha_options: Optional[List[float]] = None,
        batch_size: int = 32,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        ceiling: Optional[np.ndarray] = None,
    ):
        """
        Args:
            input_feature_dim: Dimensionality of input features
            output_dim: Number of target variables for regression
            alpha_options: Ridge regularization strengths to try (cross-validated)
            batch_size: Batch size for feature extraction
            device: Device to use ('cuda' or 'cpu')
            ceiling: Optional ceiling values for normalized metrics
        """
        self.alpha_options = alpha_options if alpha_options else [
            1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6
        ]
        self._mean, self._std = None, None
        self.device = device
        self.input_feature_dim = input_feature_dim
        self.internal_output_dim = output_dim
        self.batch_size = batch_size
        self.ceiling = ceiling
        self.best_alpha = None
        self.coef_ = None
        self.intercept_ = None

        # Initialize parent with minimal config (we override most methods)
        super().__init__(
            num_classes=output_dim,
            input_feature_dim=input_feature_dim,
            internal_model_type="linear",
            lr_options=[0.001],  # Not used
            wd_options=[0.01],   # Not used
            n_epochs=1,
            patience=1,
            batch_size=batch_size,
            device=device,
            ceiling=ceiling,
            task_type="regression",
        )

    @torch.no_grad()
    def _precompute_normalization_stats(self, extractor, dataloader):
        """Compute mean and std for feature normalization."""
        n = 0
        mean = None
        M2 = None

        for batch_data, _ in tqdm(dataloader, desc="Pre-computing normalization stats"):
            feats = (extractor.extract_features_for_batch(batch_data)
                     if isinstance(batch_data, dict)
                     else extractor.extract_features_for_batch(batch_data.to(self.device)))
            X = feats.reshape(-1, feats.shape[-1]).float()

            m = X.shape[0]
            batch_mean = X.mean(dim=0)
            batch_M2 = ((X - batch_mean) ** 2).sum(dim=0)

            if mean is None:
                mean = batch_mean.clone()
                M2 = batch_M2.clone()
                n = m
                continue

            delta = batch_mean - mean
            new_n = n + m
            mean = mean + delta * (m / new_n)
            M2 = M2 + batch_M2 + delta.pow(2) * (n * m / new_n)
            n = new_n

        var = M2 / max(n - 1, 1)
        std = var.sqrt()
        # Units with no spread on the training set are only centred
        # (as sklearn's StandardScaler does), so held-out values stay finite.
        std[std < 10 * torch.finfo(std.dtype).eps] = 1.0
        self._mean, self._std = mean, std

    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        if self._mean is not None and self._std is not None:
            return (features - self._mean) / self._std
        return features

    @torch.no_grad()
    def _collect_all_data(self, extractor, dataloader):
        """
        Collect all features and labels for closed-form solution.
        When D >> N, we use the dual formulation which requires storing X.

        Returns:
            X: (N, D) tensor on CPU
            y: (N, T) tensor on CPU
        """
        all_features = []
        all_labels = []

        for batch_data, batch_labels in tqdm(dataloader, desc="Collecting data"):
            # Extract features
            if isinstance(batch_data, dict):
                features = extractor.extract_features_for_batch(batch_data)
            else:
                features = extractor.extract_features_for_batch(
                    batch_data.to(self.device))
            features = self._normalize_features(features)

            # Get labels
            if isinstance(batch_labels, tuple):
                labels = batch_labels[1] if len(
                    batch_labels) > 1 else batch_labels[0]
            else:
                labels = batch_labels
            labels = labels.to(self.device).float()

            # Handle shapes
            if features.ndim == 3:
                B, T, D = features.shape
                features = features.reshape(B * T, D)
            if labels.ndim == 1:
                labels = labels.unsqueeze(1)
            if labels.ndim == 3:
                B, T, D_out = labels.shape
                labels = labels.reshape(B * T, D_out)

            # Move to CPU to save GPU memory
            all_features.append(features.cpu())
            all_labels.append(labels.cpu())

        X = torch.cat(all_features, dim=0)
        y = torch.cat(all_labels, dim=0)

        return X, y

    @torch.no_grad()
    def _solve_ridge(self, X, y, alpha):
        """
        Solve the closed-form ridge equation.

        Uses dual formulation when D > N to save memory:
        - Primal (D <= N): w = (X'X + αI_D)⁻¹X'y
        - Dual (D > N): w = X'(XX' + αI_N)⁻¹y

        Args:
            X: (N, D) feature matrix (centered)
            y: (N, T) target matrix (centered)
            alpha: Ridge regularization strength

        Returns:
            coef: (D, T) weight matrix
        """
        N, D = X.shape

        if D <= N:
            # Primal formulation: w = (X'X + αI)⁻¹X'y
            # Compute on GPU in chunks if needed
            print(f"  Using primal formulation (D={D} <= N={N})")
            X_gpu = X.to(self.device)
            y_gpu = y.to(self.device)

            XtX = X_gpu.T @ X_gpu
            Xty = X_gpu.T @ y_gpu

            I = torch.eye(D, device=self.device, dtype=XtX.dtype)
            XtX_reg = XtX + alpha * I

            try:
                coef = torch.linalg.solve(XtX_reg, Xty)
            except RuntimeError:
                coef = torch.linalg.lstsq(XtX_reg, Xty).solution

            return coef.cpu()
        else:
            # Dual formulation: w = X'(XX' + αI)⁻¹y
            # XX' is N×N which is much smaller than X'X (D×D) when D >> N
            print(f"  Using dual formulation (D={D} > N={N})")

            # Compute XX' on GPU (N×N matrix)
            X_gpu = X.to(self.device)
            y_gpu = y.to(self.device)

            XXt = X_gpu @ X_gpu.T  # (N, N)

            I = torch.eye(N, device=self.device, dtype=XXt.dtype)
            XXt_reg = XXt + alpha * I

            try:
                # Solve (XX' + αI)⁻¹y
                XXt_inv_y = torch.linalg.solve(XXt_reg, y_gpu)  # (N, T)
            except RuntimeError:
                XXt_inv_y = torch.linalg.lstsq(XXt_reg, y_gpu).solution

            # w = X' @ (XX' + αI)⁻¹y
            coef = X_gpu.T @ XXt_inv_y  # (D, T)

            return coef.cpu()

    @torch.no_grad()
    def _evaluate_with_coef(self, X, y, coef, X_mean, y_mean):
        """Evaluate predictions using precomputed coefficients."""
        # Predictions: y_pred = X @ coef + intercept
        # intercept = y_mean - X_mean @ coef
        intercept = y_mean - X_mean @ coef

        preds = X @ coef + intercept

        preds_np = preds.numpy()
        targets_np = y.numpy()

        # Compute median Pearson correlation
        correlations = []
        for i in range(targets_np.shape[1]):
            r, _ = pearsonr(targets_np[:, i], preds_np[:, i])
            correlations.append(r if not np.isnan(r) else 0)

        return np.median(correlations)

    def train_and_evaluate(
        self,
        extractor,
        train_dataloader,
        val_dataloader=None,
        test_dataloader=None,
        scheduler_type=None,
    ):
        """
        Train using closed-form ridge and evaluate.
        Uses dual formulation when D > N to save memory.
        """
        # Get output dimension from data
        _, labels_tensor = next(iter(train_dataloader))
        if isinstance(labels_tensor, tuple):
            labels_tensor = labels_tensor[1] if len(
                labels_tensor) > 1 else labels_tensor[0]
        self.internal_output_dim = labels_tensor.shape[-1] if labels_tensor.ndim > 1 else 1

        # Precompute feature normalization stats
        self._precompute_normalization_stats(extractor, train_dataloader)

        # Collect all training data
        print("Collecting training data for closed-form ridge...")
        X_train, y_train = self._collect_all_data(extractor, train_dataloader)

        # Collect validation data
        if val_dataloader is not None:
            print("Collecting validation data...")
            X_val, y_val = self._collect_all_data(extractor, val_dataloader)
        else:
            X_val, y_val = X_train, y_train

        # Compute means for centering
        X_mean = X_train.mean(dim=0)
        y_mean = y_train.mean(dim=0)

        # Center training data
        X_train_centered = X_train - X_mean
        y_train_centered = y_train - y_mean

        N, D = X_train.shape
        print(f"Training data: N={N} samples, D={D} features")

        # Cross-validate to find best alpha
        print(
            f"Cross-validating over {len(self.alpha_options)} alpha values...")
        best_score = -float('inf')
        best_alpha = self.alpha_options[0]
        best_coef = None

        for alpha in tqdm(self.alpha_options, desc="Alpha search"):
            coef = self._solve_ridge(X_train_centered, y_train_centered, alpha)

            # Evaluate on validation data
            score = self._evaluate_with_coef(
                X_val, y_val, coef, X_mean, y_mean)

            print(f"  Alpha {alpha:.2e}: validation Pearson = {score:.4f}")

            if score > best_score:
                best_score = score
                best_alpha = alpha
                best_coef = coef

        self.coef_ = best_coef.to(self.device)
        self.intercept_ = (y_mean - X_mean @ best_coef).to(self.device)
        self.best_alpha = best_alpha
        print(f"Best alpha: {best_alpha}, validation score: {best_score:.4f}")

        if wandb.run:
            wandb.log({
                "best_alpha": best_alpha,
                "best_val_score": best_score,
            })

        # Evaluate on test set
        final_scores = {}
        if test_dataloader is not None and self.coef_ is not None:
            all_preds = []
            all_targets = []

            for batch_data, batch_labels in tqdm(test_dataloader, desc="Evaluating on test set"):
                if isinstance(batch_data, dict):
                    features = extractor.extract_features_for_batch(batch_data)
                else:
                    features = extractor.extract_features_for_batch(
                        batch_data.to(self.device))
                features = self._normalize_features(features)

                if isinstance(batch_labels, tuple):
                    labels = batch_labels[1] if len(
                        batch_labels) > 1 else batch_labels[0]
                else:
                    labels = batch_labels
                labels = labels.to(self.device).float()

                if features.ndim == 3:
                    B, T, D = features.shape
                    features = features.reshape(B * T, D)
                if labels.ndim == 1:
                    labels = labels.unsqueeze(1)
                if labels.ndim == 3:
                    B, T, D_out = labels.shape
                    labels = labels.reshape(B * T, D_out)

                preds = features @ self.coef_ + self.intercept_
                all_preds.append(preds.cpu())
                all_targets.append(labels.cpu())

            test_preds = torch.cat(all_preds, dim=0)
            test_targets = torch.cat(all_targets, dim=0)

            final_scores = self._calculate_final_scores(
                test_targets, test_preds)
            final_scores['preds'] = test_preds.numpy()
            final_scores['gt'] = test_targets.numpy()

        final_scores['best_hyperparams'] = {'alpha': best_alpha}
        final_scores['best_val_score_during_grid_search'] = best_score
        return final_scores

    def compute_raw(self, extractor, train_dataloader, val_dataloader=None, test_dataloader=None):
        return self.train_and_evaluate(extractor, train_dataloader, val_dataloader, test_dataloader)


class OnlineAttentionRegressor(OnlineLinearRegressor):
    def __init__(
        self,
        input_feature_dim: int,
        num_classes: int = 0,
        output_dim: int = 1,
        lr_options: Optional[List[float]] = None,
        wd_options: Optional[List[float]] = None,
        n_epochs: int = 25,
        patience: int = 5,
        batch_size: int = 32,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        ceiling: Optional[np.ndarray] = None,
        scheduler_type: str = 'reduce_on_plateau',
    ):
        """
        Online Attention-based Regressor with L2 regularization via SGD weight decay.
        Uses attention pooling instead of simple linear projection.

        Args:
            input_feature_dim: Dimensionality of input features
            num_classes: Unused for regression, kept for compatibility
            output_dim: Number of target variables for regression
            lr_options: Learning rates to try in grid search.
            wd_options: Weight decay options for grid search.
            n_epochs: Maximum number of training epochs.
            patience: Early stopping patience.
            batch_size: Batch size for training.
            device: Device to use ('cuda' or 'cpu').
            ceiling: Optional ceiling values for normalized metrics.
            scheduler_type: Type of LR scheduler to use.
        """
        # Set up alpha and validate scheduler type (copied from parent)
        self.alpha = [0, 0.05, 0.1]
        self._mean, self._std = None, None

        if scheduler_type not in ['reduce_on_plateau', 'warmup_stable_decay', 'deterministic_scheduler', 'warmup_cosine']:
            raise ValueError(
                f"Invalid scheduler_type: {scheduler_type}. Choose 'reduce_on_plateau' or 'warmup_stable_decay'.")
        self.scheduler_type = scheduler_type

        effective_wd_options = wd_options if wd_options else [
            2 * alpha for alpha in self.alpha]

        self.internal_model_type = "attention"
        # Call OnlineMetric.__init__ directly, skipping OnlineLinearRegressor's __init__
        OnlineMetric.__init__(
            self,
            num_classes=output_dim,
            input_feature_dim=input_feature_dim,
            internal_model_type="attention",  # Use attention instead of linear
            lr_options=lr_options if lr_options else [1e-4, 1e-5],
            wd_options=effective_wd_options,
            n_epochs=n_epochs,
            patience=patience,
            batch_size=batch_size,
            device=device,
            ceiling=ceiling,
            task_type="regression",
            scheduler_type=scheduler_type,
        )
        self.internal_output_dim = output_dim
