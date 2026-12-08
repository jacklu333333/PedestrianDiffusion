from .baseDiffusionModule import baseDiffusionModule
from .common_imports import *
from .utils import *


class DiffusionModelPL(baseDiffusionModule):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        from .DiT import DiT

        self.model = DiT(
            input_size=32,
            patch_size=2,
            in_channels=2,
            hidden_size=1024,
            depth=24,
            num_heads=16,
            mlp_ratio=4.0,
            class_dropout_prob=0.1,
            num_classes=10,
            learn_sigma=True,
        )

        from .diffusion import create_diffusion

        self.diffusion = create_diffusion(
            timestep_respacing="",
            noise_schedule="squaredcos_cap_v2",
            
            
            sigma_small=False,
            predict_xstart=True,
            learn_sigma=True,
            rescale_learned_sigmas=False,
            diffusion_steps=1000,
        )

        self.ema = ModelEmaV3(
            self.model,
            decay=config["ema_decay"],
        )

        self.loss = myspecialLoss(self.config["loss"])
        

    def on_train_start(self) -> None:
        return super().on_train_start()

    def forward(self, x):
        raise NotImplementedError

    def forward_model(self, x: torch.Tensor, original: torch.tensor, t: torch.Tensor):
        x = rearrange(x, "b c ( w h)-> b c w h", w=32, h=32)
        out = self.model(x)
        out = rearrange(out, "b c w h -> b c (w h)")

        return out

    def _get_regularization(self):
        l1_loss, l2_loss = torch.tensor(
            0.0, requires_grad=True, device=self.device
        ), torch.tensor(0.0, requires_grad=True, device=self.device)
        for param in self.model.parameters():
            l1_loss = l1_loss + torch.norm(param, 1)
            l2_loss = l2_loss + torch.norm(param, 2)

        return l1_loss, l2_loss

    def l1_l2_regularization(self):
        l1_loss, l2_loss = self._get_regularization()
        if not hasattr(self, "l1_loss"):
            self.l1_loss = l1_loss
            self.l2_loss = l2_loss

        return l1_loss / self.l1_loss, l2_loss / self.l2_loss

    def special_forward(self, batch, mode):
        x, y, L, activity = batch
        x, y = self.sample_noise((x, y), 0, dataL=L)
        timesteps = torch.randint(
            0,
            self.config["num_time_steps"],
            (x.shape[0],),
            requires_grad=False,
            device=x.device,
        )
        x, y = rearrange(x, "b c (w h) -> b c w h", w=32, h=32), rearrange(
            y, "b c (w h) -> b c w h", w=32, h=32
        )

        model_kwargs = dict(y=activity)
        loss_dict = self.diffusion.training_losses(
            self.model,
            y,
            timesteps,
            model_kwargs,
            noise=x,
        )
        loss = loss_dict["loss"].mean()
        l1_reg, l2_reg = self.l1_l2_regularization()

        self.log_dict(
            {
                f"total_loss/{mode}": loss + l1_reg + l2_reg,
                f"l1_loss/{mode}": l1_reg,
                f"l2_loss/{mode}": l2_reg,
                f"loss/{mode}": loss,
            },
            on_step=True if mode == "train" else False,
            on_epoch=True,
            prog_bar=True if mode == "train" else False,
            sync_dist=True,
        )

        return loss

    def training_step(self, batch, batch_idx):
        return self.special_forward(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.special_forward(batch, "val")

    def test_step(self, batch, batch_idx):
        
        x, y, L, activity = batch
        x, y = self.sample_noise((x, y), 0, dataL=L)

        x, y = rearrange(x, "b c (w h) -> b c w h", w=32, h=32), rearrange(
            y, "b c (w h) -> b c w h", w=32, h=32
        )

        model_kwargs = dict(y=activity)
        sample_fn = self.model.forward
        sample = self.diffusion.p_sample_loop(
            sample_fn,
            x.shape,
            x,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
            device=self.device,
        )
        
        loss = F.mse_loss(sample, y)

        sample, y = rearrange(sample, "b c w h -> b c (w h)"), rearrange(
            y, "b c w h -> b c (w h)"
        )
        sample, y = self.postprocessing((sample, y, L))
        metrics = {}
        for key, metric in self.metrics["test"].items():
            metrics[key] = metric(sample, y)

        self.log("loss/test", loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log_dict(metrics, sync_dist=True, on_step=False, on_epoch=True)

        return loss

    def on_train_start(self):
        
        
        return super().on_train_start()

    def on_train_batch_end(
        self,
        outputs,
        batch,
        batch_idx,
    ) -> None:
        if hasattr(self, "ema"):
            self.ema.update(self.model)
        return super().on_train_batch_end(outputs, batch, batch_idx)

    def on_train_epoch_end(self):
        for case in ["train", "val", "test"]:
            self.loss.clear_history(mode=case)
        return super().on_train_epoch_end()

    def predict_step(self, batch, batch_idx, dataloader_idx=None):
        sample = 10
        times = torch.randint(0, self.config["num_time_steps"], (sample,))
        seq = []
        x, y = batch
        seq.append(x)
        for t in reversed(range(1, self.config["num_time_steps"])):
            restoation, output, epsilon, total_loss = self.special_forward(
                (seq[-1], y), "pred"
            )
            assert torch.all(torch.isfinite(output)), "output is not finite"

            if t in times:
                seq.append(output)

        return seq

    def configure_optimizers(self):
        self.config["lr"] = self.lr
        self.save_hyperparameters(self.config)
        
        optimizer = optim.AdamW(self.parameters(), lr=self.lr)
        
        
        scheduler = CosineWarmupScheduler(optimizer, warmup=50, max_iters=250)
        
        
        
        
        
        
        
        
        
        
        
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "loss/train_step",
                "interval": "step",
                
                
                "frequency": 1,
            },
        }
