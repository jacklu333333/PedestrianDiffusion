from .common_imports import *


class accelerationError(nn.Module):
    def __init__(self):
        super(accelerationError, self).__init__()
        self.loss = nn.L1Loss()
        

    def forward(self, x, y):
        
        loss = self.loss(x[:, :3], y[:, :3])
        return loss.mean()
