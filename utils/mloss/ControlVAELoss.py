from .common_imports import *


class ControlVAELoss(nn.Module):
    def __init__(
        self,
        latent_space_numel,
        target_kl=10.0,
        kl_kp=0.01,
        kl_ki=0.0001,
        beta_min=1e-5,
        beta_max=1000.0,
    ):
        super().__init__()
        
        self.log_vars = nn.Parameter(torch.zeros(4))

        self.latent_space_numel = latent_space_numel

        
        
        
        self.target_kl = target_kl
        self.kp = kl_kp  
        self.ki = kl_ki  
        self.beta_min = beta_min
        self.beta_max = beta_max

        
        
        self.register_buffer("kl_beta", torch.tensor(1.0))
        self.register_buffer("kl_error_integral", torch.tensor(0.0))

    def update_beta(self, current_kl):
        
        
        
        error = current_kl.item() - self.target_kl

        self.kl_error_integral += error

        
        
        pid_output = self.kp * error + self.ki * self.kl_error_integral

        
        
        pid_output = torch.clamp(torch.tensor(pid_output), min=-2.0, max=2.0)

        new_beta = self.kl_beta * torch.exp(pid_output)

        
        self.kl_beta = torch.clamp(new_beta, min=self.beta_min, max=self.beta_max)

    def forward(self, recon_x_f, x_f, recon_x_t, x_t, mu, logvar):
        
        cof = 1e-4
        recon_t_loss_acc = F.mse_loss(recon_x_t[:, :3] / cof, x_t[:, :3] / cof)

        cof = 1e-2 / 180 * torch.pi
        recon_t_loss_gyr = F.mse_loss(recon_x_t[:, 3:] / cof, x_t[:, 3:] / cof)

        recon_f_loss_acc = F.huber_loss(
            recon_x_f[:, :3] * 1e3, x_f[:, :3] * 1e3, delta=1e-3
        )
        recon_f_loss_gyr = F.huber_loss(
            recon_x_f[:, 3:] * 1e3, x_f[:, 3:] * 1e3, delta=1e-3
        )

        losses = [
            recon_t_loss_acc,
            recon_t_loss_gyr,
            recon_f_loss_acc,
            recon_f_loss_gyr,
        ]

        
        recon_loss_weighted = 0
        for i, l in enumerate(losses):
            recon_loss_weighted += torch.exp(-self.log_vars[i]) * l + self.log_vars[i]

        

        
        
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        kl_loss_mean = torch.mean(kl_div)  
        kl_loss_mean = kl_loss_mean / self.latent_space_numel

        
        if self.training:
            
            self.update_beta(kl_loss_mean.detach())

        
        weighted_kl_loss = self.kl_beta * kl_loss_mean

        
        total_loss = recon_loss_weighted + weighted_kl_loss

        return {
            "loss_total": total_loss,
            "kl_loss": kl_loss_mean,
            "current_beta": self.kl_beta,  
            "recon_loss_acc": F.mse_loss(
                recon_x_t[:, :3] * 1000, x_t[:, :3] * 1000
            ),  
            "recon_loss_gyr": F.mse_loss(
                recon_x_t[:, 3:] * 1800 / torch.pi, x_t[:, 3:] * 1800 / torch.pi
            ),
        }
