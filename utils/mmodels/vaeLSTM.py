import torch
import torch.nn as nn
import torch.nn.functional as F


class vaeLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, num_layers=1, seq_len=100):
        pass
        super(vaeLSTM, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.seq_len = seq_len

        
        
        
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

        
        
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)

        
        
        self.decoder_input = nn.Linear(latent_dim, hidden_dim)

        
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,  
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,  
        )

        
        self.final_layer = nn.Linear(hidden_dim, input_dim)

    def reparameterize(self, mu, logvar):
        pass
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        pass
        
        
        x = x.permute(0, 2, 1)
        batch_size = x.size(0)

        
        
        
        _, (h_n, _) = self.encoder_lstm(x)

        
        
        
        
        h_forward = h_n[-2, :, :]
        h_backward = h_n[-1, :, :]
        h_encoded = torch.cat([h_forward, h_backward], dim=1)  

        
        mu = self.fc_mu(h_encoded)
        logvar = self.fc_logvar(h_encoded)
        z = self.reparameterize(mu, logvar)  

        
        
        
        z_projected = self.decoder_input(z)  

        
        z_repeated = z_projected.unsqueeze(1).repeat(1, self.seq_len, 1)

        
        
        decoder_output, _ = self.decoder_lstm(z_repeated)

        
        recon_x = self.final_layer(decoder_output)  

        
        recon_x = recon_x.permute(0, 2, 1)

        return recon_x, mu, logvar

    def encode(self, x):
        
        x = x.permute(0, 2, 1)

        
        _, (h_n, _) = self.encoder_lstm(x)

        h_forward = h_n[-2, :, :]
        h_backward = h_n[-1, :, :]
        h_encoded = torch.cat([h_forward, h_backward], dim=1)  

        
        mu = self.fc_mu(h_encoded)
        logvar = self.fc_logvar(h_encoded)
        z = self.reparameterize(mu, logvar)  

        return z

    def decode(self, z):
        batch_size = z.size(0)

        
        z_projected = self.decoder_input(z)  

        
        z_repeated = z_projected.unsqueeze(1).repeat(1, self.seq_len, 1)

        
        decoder_output, _ = self.decoder_lstm(z_repeated)

        
        recon_x = self.final_layer(decoder_output)  

        
        recon_x = recon_x.permute(0, 2, 1)

        return recon_x

    def deleteDecoder(self):
        del self.decoder_lstm
        del self.final_layer
        del self.decoder_input

    def deleteEncoder(self):
        del self.encoder_lstm
        del self.fc_mu
        del self.fc_logvar
