from .common_imports import *
from .CosSimMetric import CosSimMetric


class simclr_loss(nn.Module):
    def __init__(self, reduction="mean"):
        super(simclr_loss, self).__init__()
        self.metric_x = CosSimMetric(
            channel_index=[0, 1, 2], norm=False, reduction="none"
        )
        
        
        self.reduction = reduction

    def forward(self, x, y):
        
        
        
        
        loss = 1 - self.metric_x(x, y)["loss"]
        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        elif self.reduction == "none":
            loss = loss
        return loss
