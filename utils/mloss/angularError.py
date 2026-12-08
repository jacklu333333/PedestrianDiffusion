from .common_imports import *


class angularError(nn.Module):
    def __init__(self):
        super(angularError, self).__init__()
        
        self.loss = nn.L1Loss()
        

    def forward(self, x, y):
        
        
        
        
        loss = self.loss(
            x[:, 3:].cumsum(dim=-1) * 0.01,
            y[:, 3:].cumsum(dim=-1) * 0.01,
        )
        return loss.mean()
