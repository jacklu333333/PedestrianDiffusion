import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEConv1D(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, seq_len=100):
        pass
        super(VAEConv1D, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.seq_len = seq_len

        
        
        
        
        self.encoder_conv = nn.Conv1d(
            in_channels=input_dim,
            out_channels=hidden_dim,
            kernel_size=seq_len,
            stride=1,
            padding=0,
        )

        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        
        
        self.decoder_input = nn.Linear(latent_dim, hidden_dim)

        
        
        self.decoder_conv = nn.ConvTranspose1d(
            in_channels=hidden_dim,
            out_channels=input_dim,
            kernel_size=seq_len,
            stride=1,
            padding=0,
        )

    def reparameterize(self, mu, logvar):
        pass
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        pass
        
        
        h = self.encoder_conv(x)  

        
        h_flat = h.view(h.size(0), -1)  

        
        mu = self.fc_mu(h_flat)
        logvar = self.fc_logvar(h_flat)
        z = self.reparameterize(mu, logvar)  

        
        
        z_projected = self.decoder_input(z)  

        
        z_reshaped = z_projected.view(
            z_projected.size(0), self.hidden_dim, 1
        )  

        
        recon_x = self.decoder_conv(z_reshaped)  

        return recon_x, mu, logvar

    def encode(self, x):
        
        h = self.encoder_conv(x)
        h_flat = h.view(h.size(0), -1)

        
        mu = self.fc_mu(h_flat)
        logvar = self.fc_logvar(h_flat)
        z = self.reparameterize(mu, logvar)
        return z

    def decode(self, z):
        batch_size = z.size(0)

        
        z_projected = self.decoder_input(z)
        z_reshaped = z_projected.view(z_projected.size(0), self.hidden_dim, 1)

        
        recon_x = self.decoder_conv(z_reshaped)
        return recon_x

    def deleteDecoder(self):
        del self.decoder_conv
        del self.decoder_input

    def deleteEncoder(self):
        del self.encoder_conv
        del self.fc_mu
        del self.fc_logvar
