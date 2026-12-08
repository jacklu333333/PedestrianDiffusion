from .common_imports import *


class CosSimMetric(nn.Module):
    def __init__(self, channel_index: list, norm=False, reduction="mean"):
        super(CosSimMetric, self).__init__()
        
        self.loss = torch.vmap(F.cosine_similarity)
        self.channel_index = channel_index
        self.norm = norm
        self.reduction = reduction

    def forward(self, x, y, steps=None):
        
        

        x = x[:, self.channel_index]
        y = y[:, self.channel_index]

        if self.norm:
            x = x.norm(dim=1, keepdim=True)
            y = y.norm(dim=1, keepdim=True)

        loss = self.loss(x, y)

        if steps is not None:
            sign = torch.sign(loss)
            loss = loss.clamp(min=-1, max=1)
            loss = torch.pow(loss.abs(), steps.reshape(loss.shape[0], 1)).mul(sign)

        if loss.numel() <= 1:
            print(cl.Fore.red)
            print(x.shape, y.shape)
            print(f"Warning: CosSimMetric returning single value {loss.item()}")
            print(cl.Style.reset)

        result = {
            "mean": loss.mean(),
            "std": loss.std(),
        }
        if self.reduction is not "mean":
            result["loss"] = loss
        return result


































