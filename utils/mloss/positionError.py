from .common_imports import *


class positionError(nn.Module):
    def __init__(self):
        super(positionError, self).__init__()
        
        self.loss = nn.L1Loss()
        

    def forward(self, x, y):
        
        
        
        
        loss = self.loss(
            x[:, :3].cumsum(dim=-1).cumsum(dim=-1) * 0.01**2,
            y[:, :3].cumsum(dim=-1).cumsum(dim=-1) * 0.01**2,
        )
        return loss.mean()
