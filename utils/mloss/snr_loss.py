import torch
import torch.nn as nn
import torch.nn.functional as F


class SNRLoss(nn.Module):
    pass

    def __init__(self, reduction="mean"):
        pass
        super().__init__()
        if reduction not in ["mean", "sum", "none"]:
            raise ValueError(
                f"Invalid reduction type: {reduction}. "
                "Supported types are 'mean', 'sum', 'none'."
            )
        self.reduction = reduction

    def forward(
        self, preds: torch.Tensor, target: torch.Tensor, snr: torch.Tensor
    ) -> torch.Tensor:
        pass
        
        error = F.mse_loss(preds, target, reduction="none")

        
        
        
        error = error.flatten(start_dim=1)
        snr = snr.view(-1, 1)

        
        snr = torch.clamp(snr, min=1e-8)

        
        loss_weight = 1.0 / snr

        
        loss = loss_weight * error

        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  
            return loss
