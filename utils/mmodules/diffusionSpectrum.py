from .baseDiffusionModule import baseDiffusionModule
from .common_imports import *
from .utils import *


class diffusionSpectrum(baseDiffusionModule):
    def __init__(self, config):
        super(diffusionSpectrum, self).__init__(config)
        self.freq_loss = nn.L1Loss(reduction="sum")
        self.time_loss = nn.L1Loss(reduction="sum")
        self.time_sum_loss = nn.L1Loss(reduction="sum")
        self.freq_sim = nn.CosineSimilarity(dim=1)
        self.special_loss = spectrumMultiTaskLoss(dt=1.0 / self.config["sampling_rate"])
        self.eps = 1e-5

        
        
        

        self.model = UNet2DModel(
            sample_size=(32, 32),
            in_channels=12,
            out_channels=6,
            
            
            
            
            
            down_block_types=(
                "AttnDownBlock2D",
                "AttnDownBlock2D",
                "AttnDownBlock2D",
                "AttnDownBlock2D",
            ),
            mid_block_type=None,
            up_block_types=(
                "AttnUpBlock2D",
                "AttnUpBlock2D",
                "AttnUpBlock2D",
                "AttnUpBlock2D",
            ),
            
            
            
            
            downsample_type="resnet",
            upsample_type="resnet",
            dropout=0.1,
            
            attention_head_dim=8,
            norm_num_groups=32,
            attn_norm_num_groups=32,
            
            
            
            
            num_class_embeds=len(DATASET_DICT),
            num_train_timesteps=self.config["num_time_steps"],
        )

        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        

        del self.scheduler
        self.scheduler = DPMSolverMultistepScheduler(
            num_train_timesteps=self.config["num_time_steps"],
            beta_start=self.config["scheduler_s"],
            beta_end=self.config["scheduler_e"],
            beta_schedule=self.config["scheduler_mode"],
            
            
            
            solver_order=2,
            
            
            
            
            
            
            
            euler_at_final=True,
            
            
            
            
            final_sigmas_type="zero",  
            
            variance_type="v_prediction",
            
            
            
        )

        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        

        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        

    def on_train_start(self):
        return super().on_train_start()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.config["ema"]["enable"] and hasattr(self, "ema"):
            params = [p for p in self.model.parameters() if p.numel() > 0]
            if hasattr(self, "input_norm"):
                params += [p for p in self.input_norm.parameters() if p.numel() > 0]
            self.ema.step(params)
        return super().on_train_batch_end(outputs, batch, batch_idx)

    def on_train_epoch_end(self):
        if (
            not self.config["peek_testing"]["enable"]
            or self.current_epoch < self.config["peek_testing"]["after"]
            or (self.current_epoch + 1 - self.config["peek_testing"]["after"])
            % self.config["peek_testing"]["n_epochs"]
            != 0
        ):
            return super().on_train_epoch_end()
        self.peeking()

        return super().on_train_epoch_end()

    @rank_zero_only
    def peeking(self):
        if not hasattr(self.trainer.datamodule, "test_dataset"):
            self.trainer.datamodule.setup("test")
        dataloader = self.trainer.datamodule.test_dataloader()
        self.eval()
        outputs = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader, desc="Peek Test")):
                batch = self.transfer_batch_to_device(batch, self.device, batch_idx)
                out = self.sequential_forward(batch, mode="peek_testing")
                outputs.append(out)

        self.on_test_epoch_end()

    def on_test_start(self):
        self.estimation_result = {
            "dataX": [],
            "dataY": [],
            "dataL": [],
            "name": [],
            "index": [],
            "label": [],
        }
        return super().on_test_start()

    def training_step(self, batch, batch_idx):
        return self.regular_forward(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.regular_forward(batch, "val")

    def test_step(self, batch, batch_idx):
        loss, result_dict = self.sequential_forward(batch, mode="test")
        return {"loss": loss, "results": result_dict}

    def predict_step(self, batch, batch_idx):
        return self.sequential_forward(batch, mode="predict")[1]

    def forward_model(
        self,
        x: torch.Tensor,
        original: torch.tensor,
        t: torch.Tensor,
        encoding: torch.tensor,
        class_labels,
    ):
        out = self.toObservation(x)

        out = self.model(
            sample=out,
            
            timestep=t,
            class_labels=class_labels,
            
            
        ).sample

        assert torch.isfinite(
            out
        ).all(), 'The estimate is not finite in the function "forward_model"'

        out = self.deObservation(out)
        return out

    def compute_loss(
        self,
        freq_estimate,
        freq_target,
        time_estimate,
        time_target,
        timesteps,
        mode,
    ):
        batch_size, channels = freq_target.shape[:2]
        
        
        
        
        
        
        
        
        
        
        

        
        aux_mask = (timesteps - 1).clamp(min=0) == 0
        
        

        
        
        
        
        
        

        freq_sim = torch.vmap(self.freq_sim.forward)(
            freq_estimate.reshape(batch_size, channels, -1),
            freq_target.reshape(batch_size, channels, -1),
        )
        sign = torch.sign(freq_sim)
        freq_sim = (
            torch.pow(
                freq_sim.abs().clamp(min=0, max=1),
                timesteps.reshape(freq_sim.shape[0], 1, 1) + 1,
            )
            .mul(sign)
            .mean()
        )
        assert torch.isfinite(freq_sim).all(), "The frequency similarity is not finite"

        time_sim = torch.vmap(self.freq_sim.forward)(
            time_estimate.reshape(time_estimate.shape[0], channels, -1),
            time_target.reshape(time_target.shape[0], channels, -1),
        )
        sign = torch.sign(time_sim)
        time_sim = (
            torch.pow(
                time_sim.abs().clamp(min=0, max=1),
                timesteps.reshape(time_sim.shape[0], 1, 1) + 1,
            )
            .mul(sign)
            .mean()
        )
        assert torch.isfinite(time_sim).all(), "The time similarity is not finite"

        losses = self.special_loss(
            y_hat_f=freq_estimate,
            y_f=freq_target,
            y_hat_t=time_estimate,
            y_t=time_target,
            timesteps=timesteps,
        )

        
        
        
        
        
        
        
        
        
        
        
        for key in list(losses.keys()):
            losses[f"{key}/{mode}"] = losses.pop(key)
        losses[f"freq_sim/{mode}"] = freq_sim
        losses[f"time_sim/{mode}"] = time_sim
        losses[f"freq_sim_c/{mode}"] = 1 - freq_sim
        losses[f"time_sim_c/{mode}"] = 1 - time_sim
        return losses

    def _generate_noise(self, x, y):
        noise = x
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        return noise
        
        

    def _generate_target(self, y, noise, timesteps):
        target = self.add_noise(
            original=y,
            noise=noise,
            t=(timesteps - 1).clamp(0, self.config["target_time_steps"]),
        )

        return target

    def regular_forward(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mode: str,
    ) -> torch.Tensor:
        
        return self.VLB(batch, mode)

    def TVLB(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], mode: str
    ) -> torch.Tensor:
        x = batch["dataX"]
        y = batch["dataY"]
        L = batch["dataL"]
        encoding = batch["encoding"]

        batch_size, channels = x.shape[:2]
        x, y, _ = self.sample_noise((x, y), 0, dataL=L)

        
        # encoding = latent_space.view(
        
        

        
        if mode == "train" and self.config.get("cfg_drop_prob", 0.0) > 0:
            unconditional_encoding = torch.zeros_like(encoding)
            drop_mask = (
                torch.rand(batch_size, device=self.device)
                < self.config["cfg_drop_prob"]
            )
            encoding[drop_mask] = unconditional_encoding[drop_mask]

        timesteps = torch.randint(
            0,
            self.config["target_time_steps"],
            (x.shape[0],),
            requires_grad=False,
            device=x.device,
        )
        
        
        
        
        
        

        noise = self._generate_noise(x, y)

        pseudo_observation = self.add_noise(
            original=y,
            noise=noise,
            t=timesteps,
        )

        estimate = self.forward_model(
            x=torch.cat([pseudo_observation, x], dim=1),
            original=None,
            t=timesteps,
            encoding=encoding,
            class_labels=batch["datasets"],
        )
        assert (
            estimate.shape == pseudo_observation.shape
        ), f"Shape mismatch: estimate {estimate.shape}, pseudo_observation {pseudo_observation.shape}"
        assert torch.isfinite(estimate).all(), "The estimate is not finite"

        y_hat = self.step_backward(
            original_input=pseudo_observation,
            estimate_noise=estimate,
            t=timesteps,
            target_steps=self.config["target_time_steps"],
            get_x0=False,
            different_timestamp=True,
        )
        target = self._generate_target(y, noise, timesteps)

        y_hat_t, target_t = self.postprocessing((y_hat, target, L))

        
        
        

        
        

        losses = self.compute_loss(
            freq_estimate=y_hat,
            freq_target=target,
            time_estimate=y_hat_t,
            time_target=target_t,
            timesteps=timesteps,
            mode=mode,
        )

        masks = ~self.mask_generation(
            dataL=L,
            window_size=self.config["window_size"],
            batch_size=batch_size,
            channels=channels,
        )
        
        
        
        
        
        

        y_hat_t = y_hat_t.detach() * masks
        target_t = target_t.detach() * masks
        metrics = {}
        for key, metric in self.metrics[mode].items():
            if (mode == "train" or mode == "val") and (
                "pearson" in key or "simVector" in key
            ):
                dictionary = metric(y_hat_t, target_t, steps=timesteps)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v
            elif "naive" in key:
                
                dictionary = metric(y_hat_t, target_t, dataL=L)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v
            else:
                
                dictionary = metric(y_hat_t, target_t)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v

        self.log_dict(
            dictionary=losses,
            on_step=True if mode == "train" else False,
            on_epoch=True,
            prog_bar=True if mode == "train" else False,
            sync_dist=True,
        )

        self.log_dict(
            dictionary=metrics,
            sync_dist=True,
            on_step=True if mode == "train" else False,
            on_epoch=True,
        )

        if mode == "train" and self.config["ema"]["enable"] and hasattr(self, "ema"):
            self.log(
                name=f"ema_decay/{mode}",
                value=self.ema.get_decay(self.global_step),
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
        
        if mode == "train":
            self.log(
                name=f"lr/{mode}",
                value=self.trainer.optimizers[0].param_groups[0]["lr"],
                on_step=True,
                on_epoch=False,
                prog_bar=True,
                sync_dist=True,
            )

        return losses[f"loss_total/{mode}"]

    def VLB(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mode: str,
    ) -> torch.Tensor:
        
        x = batch["dataX"]
        y = batch["dataY"]
        L = batch["dataL"]
        encoding = batch["encoding"]

        batch_size, channels = x.shape[:2]
        x, y, _ = self.sample_noise((x, y), 0, dataL=L)

        
        # encoding = latent_space.view(
        
        

        
        if mode == "train" and self.config.get("cfg_drop_prob", 0.0) > 0:
            unconditional_encoding = torch.zeros_like(encoding)
            drop_mask = (
                torch.rand(batch_size, device=self.device)
                < self.config["cfg_drop_prob"]
            )
            encoding[drop_mask] = unconditional_encoding[drop_mask]

        timesteps = torch.randint(
            0,
            self.config["target_time_steps"],
            (x.shape[0],),
            requires_grad=False,
            device=x.device,
        )
        
        
        
        
        
        

        noise = self._generate_noise(x, y)

        pseudo_observation = self.add_noise(
            original=y,
            noise=noise,
            t=timesteps,
        )

        estimate = self.forward_model(
            x=torch.cat([pseudo_observation, x], dim=1),
            original=None,
            t=timesteps,
            encoding=encoding,
            class_labels=batch["datasets"],
        )
        assert (
            estimate.shape == pseudo_observation.shape
        ), f"Shape mismatch: estimate {estimate.shape}, pseudo_observation {pseudo_observation.shape}"
        assert torch.isfinite(estimate).all(), "The estimate is not finite"

        
        
        
        
        
        
        
        
        
        
        y_hat_t, target_t = self.postprocessing((estimate, noise, L))

        losses = self.compute_loss(
            freq_estimate=estimate,
            freq_target=noise,
            
            time_estimate=y_hat_t,
            time_target=target_t,
            
            timesteps=timesteps,
            mode=mode,
        )

        
        
        

        
        

        masks = ~self.mask_generation(
            dataL=L,
            window_size=self.config["window_size"],
            batch_size=batch_size,
            channels=channels,
        )
        
        
        
        
        
        

        y_hat_t = y_hat_t.detach() * masks
        target_t = target_t.detach() * masks
        metrics = {}
        for key, metric in self.metrics[mode].items():
            if (mode == "train" or mode == "val") and (
                "pearson" in key or "simVector" in key
            ):
                dictionary = metric(y_hat_t, target_t, steps=timesteps)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v
            elif "naive" in key:
                
                dictionary = metric(y_hat_t, target_t, dataL=L)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v
            else:
                
                dictionary = metric(y_hat_t, target_t)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v

        self.log_dict(
            dictionary=losses,
            on_step=True if mode == "train" else False,
            on_epoch=True,
            prog_bar=True if mode == "train" else False,
            sync_dist=True,
        )

        self.log_dict(
            dictionary=metrics,
            sync_dist=True,
            on_step=True if mode == "train" else False,
            on_epoch=True,
        )

        if mode == "train" and self.config["ema"]["enable"] and hasattr(self, "ema"):
            self.log(
                name=f"ema_decay/{mode}",
                value=self.ema.get_decay(self.global_step),
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
        
        if mode == "train":
            self.log(
                name=f"lr/{mode}",
                value=self.trainer.optimizers[0].param_groups[0]["lr"],
                on_step=True,
                on_epoch=False,
                prog_bar=True,
                sync_dist=True,
            )

        return losses[f"loss_total/{mode}"]

    def sequential_forward(self, batch, mode="test"):
        x = batch["dataX"]
        y = batch["dataY"]
        L = batch["dataL"]
        encoding = batch["encoding"]
        batch_size, channels = x.shape[:2]

        x, y, _ = self.sample_noise((x, y), 0, dataL=L, do_noise=False)
        """
        TODO: Implement the PipeLine approach for speed up
        """
        
        

        target_testing_steps = (
            self.config["num_time_steps"]
            if mode == "test"
            else self.config["target_time_steps"]
        )
        timesteps = torch.arange(
            start=target_testing_steps - 1,
            end=-1,
            step=-1,
            device=x.device,
        )
        
        # encoding = latent_space.view(
        
        
        self.scheduler.set_timesteps(target_testing_steps)
        unconditional_encoding = torch.zeros_like(encoding)
        cfg_scale = self.config.get("cfg_scale", 1.0)

        estimate_result = self._generate_noise(x, y)
        for t in timesteps:
            assert torch.isfinite(
                estimate_result
            ).all(), f"The estimate is not finite {t}"
            step_t = torch.ones(x.shape[0], dtype=torch.long, device=x.device) * t
            
            
            
            
            # model_encoding = torch.cat([unconditional_encoding, conditional_encoding])

            estimate = self.forward_model(
                
                
                
                # encoding=model_encoding,
                x=torch.cat([estimate_result, x], dim=1),
                original=None,
                t=step_t,
                class_labels=batch["datasets"],
                encoding=encoding,
            )
            
            
            
            
            

            
            estimate_result = self.step_backward(
                original_input=estimate_result,
                estimate_noise=estimate,
                t=step_t,
                target_steps=target_testing_steps,
                
                
                different_timestamp=False,
            )

        estimate_result_t, y_t = self.postprocessing((estimate_result, y, L))
        
        losses = self.compute_loss(
            freq_estimate=estimate_result,
            freq_target=y,
            time_estimate=estimate_result_t,
            time_target=y_t,
            timesteps=torch.zeros(
                estimate_result.shape[0], device=estimate_result.device
            ),
            mode=mode,
        )

        masks = ~self.mask_generation(
            dataL=L,
            window_size=self.config["window_size"],
            batch_size=batch_size,
            channels=channels,
        )

        estimate_result_t = estimate_result_t.detach() * masks
        y_t = y_t.detach() * masks

        metrics = {}
        for key, metric in self.metrics[mode].items():
            if "naive" in key:
                
                dictionary = metric(estimate_result_t, y_t, dataL=L)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v
            else:
                
                dictionary = metric(estimate_result_t, y_t)
                for k, v in dictionary.items():
                    metrics[f"{key}_{k}"] = v

        self.log_dict(
            dictionary=metrics,
            sync_dist=True if not mode == "peek_testing" else False,
            on_step=False,
            on_epoch=True,
        )

        self.log_dict(
            dictionary=losses,
            on_step=False,
            on_epoch=True,
            prog_bar=True if mode == "test" else False,
            sync_dist=True if not mode == "peek_testing" else False,
        )
        return losses[f"loss_total/{mode}"], {
            "dataX": estimate_result_t,
            "dataY": y_t,
            "dataL": L,
            "name": batch["name"],
            "index": batch["index"],
            "label": batch["label"],
        }

    def configure_optimizers(self):
        
        params = list(self.model.parameters())

        if hasattr(self, "input_norm"):
            params += list(self.input_norm.parameters())

        if hasattr(self, "special_loss"):
            params += list(self.special_loss.parameters())

        if hasattr(self, "finalSMoother"):
            params += list(self.finalSMoother.parameters())

        optimizer = optim.AdamW(params, lr=self.lr, fused=True)
        
        overfit_check = (
            hasattr(self.trainer, "overfit_batches") and self.trainer.overfit_batches
        )
        if overfit_check:
            
            if hasattr(self, "ema"):
                del self.ema

            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=3,
                cooldown=0,
                min_lr=1e-8,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "loss_total/val",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        
        if self.config.get("train_phase", "initial") == "initial":
            accumulation = self.trainer.accumulate_grad_batches if self.trainer else 1
            num_batches = len(self.trainer.datamodule.train_dataloader())
            valid_batches = num_batches // self.trainer.world_size // accumulation

            if self.config["ema"]["enable"]:
                self.ema = diffusers.training_utils.EMAModel(
                    parameters=params,
                    decay=1 - 1 / (valid_batches),
                    update_after_step=valid_batches,
                    use_ema_warmup=True,
                    inv_gamma=valid_batches,
                    foreach=True,
                )
                self.ema.to(self.device)

            scheduler = diffusers.optimization.get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=valid_batches * self.config["warm_up"],
                num_training_steps=(
                    self.trainer.max_steps
                    if self.trainer.max_steps > 0
                    else self.trainer.max_epochs * valid_batches
                ),
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "loss_total/train",
                    "interval": "step",
                    "frequency": accumulation,
                },
            }

        
        elif self.config.get("train_phase") == "finetune":
            
            if hasattr(self, "ema"):
                del self.ema

            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=3,
                cooldown=0,
                min_lr=1e-8,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "loss_total/val",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        else:
            raise ValueError(
                f"Invalid train_phase: {self.config.get('train_phase')}. Must be 'initial' or 'finetune'."
            )




































































































































































































































































