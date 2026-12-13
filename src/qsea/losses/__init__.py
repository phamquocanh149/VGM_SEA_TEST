"""Loss functions for Q-SEA two-phase training and baseline supervision."""

from qsea.losses.objectives import (
    LossBreakdown,
    QSEALoss,
    coefficient_mse_loss,
    coordinate_importance_loss,
    margin_drop_penalty_loss,
    multi_positive_infonce_loss,
    regularization_loss,
    residual_focused_regularization_loss,
    selection_bce_loss,
    soft_english_reference_loss,
)

__all__ = [
    "LossBreakdown",
    "QSEALoss",
    "coefficient_mse_loss",
    "coordinate_importance_loss",
    "margin_drop_penalty_loss",
    "multi_positive_infonce_loss",
    "regularization_loss",
    "residual_focused_regularization_loss",
    "selection_bce_loss",
    "soft_english_reference_loss",
]
