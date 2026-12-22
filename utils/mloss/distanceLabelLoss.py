from .common_imports import *


class distanceLabelLoss(nn.Module):
    def __init__(self):
        super(distanceLabelLoss, self).__init__()
        self.loss_distance = nn.L1Loss()
        
        

    def forward(self, x, y):
        loss_distance = self.loss_distance(x, y.float())
        

        
        return loss_distance
