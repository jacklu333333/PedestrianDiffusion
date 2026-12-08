from .common_imports import *
from .utils import *


class baseDiffusionModule(pl.LightningModule):
    def __init__(self, config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        self.lr = self.config["lr"]
        self.warm_up = self.config["warm_up"]
        
        self.sensorProcessor = nn.Sequential()
        self.labelProcessor = nn.Sequential()
        self.finalLabelProcessor = nn.Sequential()
        self.scheduler = diffusers.schedulers.DDPMScheduler(
            num_train_timesteps=self.config["num_time_steps"],
            beta_start=self.config["scheduler_s"],
            beta_end=self.config["scheduler_e"],
            beta_schedule=self.config["scheduler_mode"],
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
        )
        self.toYUV = nn.Sequential(
            
            
            
            
            
            
        )
        self.toXYZ = nn.Sequential(
            
            
            batchFrequencyToTime(
                output_length=self.config["window_size"],
                n_fft=self.config["n_fft"],
            ),
            
        )
        self.toObservation = nn.Sequential(
            
            Rearrange("b c f t I -> b c (I f) t", f=16, t=32, I=2),
            
            
        )
        self.deObservation = nn.Sequential(
            
            
            Rearrange("b c (I f) t -> b c f t I", f=16, t=32, I=2),
            
        )

        
        self.metrics = {
            "train": self._generate_metrics("train"),
            "val": self._generate_metrics("val"),
            "test": self._generate_metrics("test"),
        }
        if self.config["peek_testing"]["enable"]:
            self.metrics["peek_testing"] = self._generate_metrics("peek_testing")

        
        self.save_hyperparameters(self.config)

    def preprocessing(self, batch):
        x, y, dataL = batch

        
        x_, y_ = x, y
        x_, y_ = self.to_YUV(x_, y_, dataL)

        assert torch.isfinite(x_).all(), "x is not finite"
        assert torch.isfinite(y_).all(), "y is not finite"

        return (
            x_,
            y_,
            
            None,
        )

    def forward(self, batch):
        print(
            cl.Fore.red,
            "CRITICAL WARNING: baseDiffusionModule forward called",
            cl.Style.reset,
        )
        return self.sequential_forward(batch, mode="test")

    def postprocessing(self, batch):
        x, y, dataL = batch
        x_, y_ = x, y
        
        
        x_, y_ = self.to_XYZ(x_, y_, dataL)  

        assert torch.isfinite(x_).all(), "x is not finite"
        assert torch.isfinite(y_).all(), "y is not finite"

        return x_, y_

    def mask_generation(self, dataL, window_size, batch_size, channels):
        mask = (
            torch.arange(window_size, requires_grad=False)
            .expand(batch_size, window_size)
            .to(dataL.device)
        )
        mask = mask < dataL.unsqueeze(1)
        mask = mask.unsqueeze(1).expand(-1, channels, -1)
        mask = torch.logical_not(mask)
        return mask

    def video_mask_generation(self, dataL, window_size, batch_size, channels):
        masks = []
        for i in range(dataL.shape[1]):
            mask = self.mask_generation(dataL[:, i], window_size, batch_size, channels)
            masks.append(mask)
        masks = torch.stack(masks, dim=1)
        
        return ~masks

    def sample_noise(self, batch, pad_size, dataL, do_noise=True):
        
        
        x, y = batch
        x, y = x.clone().detach(), y.clone().detach()

        x, y, encoding = self.preprocessing((x, y, dataL))

        assert torch.isfinite(x).all(), "x is not finite"
        assert torch.isfinite(y).all(), "y is not finite"

        return x, y, encoding

    def _generate_metrics(self, suffix):
        metrics = {
            
            
            
            
            
            
            
            
            f"metric_naive_distance_error_XY/{suffix}": NaiveDistanceError(
                channel_index=[0, 1],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            f"metric_naive_distance_error_X/{suffix}": NaiveDistanceError(
                channel_index=[0],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            f"metric_naive_distance_error_Y/{suffix}": NaiveDistanceError(
                channel_index=[1],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            f"metric_naive_distance_error_Z/{suffix}": NaiveDistanceError(
                channel_index=[2],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            f"metric_naive_distance_error/{suffix}": NaiveDistanceError(
                channel_index=[0, 1, 2],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            
            f"metric_acc_pearson_X/{suffix}": PearsonMetric(
                channel_index=[0], norm=False
            ),
            f"metric_acc_pearson_Y/{suffix}": PearsonMetric(
                channel_index=[1], norm=False
            ),
            f"metric_acc_pearson_Z/{suffix}": PearsonMetric(
                channel_index=[2], norm=False
            ),
            f"metric_acc_pearson_norm/{suffix}": PearsonMetric(
                channel_index=[0, 1, 2], norm=True
            ),
            
            f"metric_acc_simVector/{suffix}": CosSimMetric(
                channel_index=[0, 1, 2], norm=False
            ),
            f"metric_acc_simVector_X/{suffix}": CosSimMetric(
                channel_index=[0], norm=False
            ),
            f"metric_acc_simVector_Y/{suffix}": CosSimMetric(
                channel_index=[1], norm=False
            ),
            f"metric_acc_simVector_Z/{suffix}": CosSimMetric(
                channel_index=[2], norm=False
            ),
            f"metric_acc_simVector_norm/{suffix}": CosSimMetric(
                channel_index=[0, 1, 2], norm=True
            ),
            
            f"metric_acc_snr/{suffix}": mSNR(channel_index=[0, 1, 2], norm=False),
            f"metric_acc_snr_X/{suffix}": mSNR(channel_index=[0], norm=False),
            f"metric_acc_snr_Y/{suffix}": mSNR(channel_index=[1], norm=False),
            f"metric_acc_snr_Z/{suffix}": mSNR(channel_index=[2], norm=False),
            
            
            
            
            
            
            
            f"metric_naive_Angular_error_X/{suffix}": NaiveAngularError(
                channel_index=[3],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            f"metric_naive_Angular_error_Y/{suffix}": NaiveAngularError(
                channel_index=[4],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            f"metric_naive_Angular_error_Z/{suffix}": NaiveAngularError(
                channel_index=[5],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            f"metric_naive_Angular_error/{suffix}": NaiveAngularError(
                channel_index=[3, 4, 5],
                sampling_rate=self.config["sampling_rate"],
                avg_win=self.config["target_duration"],
            ),
            
            f"metric_gyr_pearson_X/{suffix}": PearsonMetric(
                channel_index=[3], norm=False
            ),
            f"metric_gyr_pearson_Y/{suffix}": PearsonMetric(
                channel_index=[4], norm=False
            ),
            f"metric_gyr_pearson_Z/{suffix}": PearsonMetric(
                channel_index=[5], norm=False
            ),
            f"metric_gyr_pearson_norm/{suffix}": PearsonMetric(
                channel_index=[3, 4, 5], norm=True
            ),
            
            f"metric_gyr_simVector/{suffix}": CosSimMetric(
                channel_index=[3, 4, 5], norm=False
            ),
            f"metric_gyr_simVector_X/{suffix}": CosSimMetric(
                channel_index=[3], norm=False
            ),
            f"metric_gyr_simVector_Y/{suffix}": CosSimMetric(
                channel_index=[4], norm=False
            ),
            f"metric_gyr_simVector_Z/{suffix}": CosSimMetric(
                channel_index=[5], norm=False
            ),
            f"metric_gyr_simVector_norm/{suffix}": CosSimMetric(
                channel_index=[3, 4, 5], norm=True
            ),
            
            f"metric_gyr_snr/{suffix}": mSNR(channel_index=[3, 4, 5], norm=False),
            f"metric_gyr_snr_X/{suffix}": mSNR(channel_index=[3], norm=False),
            f"metric_gyr_snr_Y/{suffix}": mSNR(channel_index=[4], norm=False),
            f"metric_gyr_snr_Z/{suffix}": mSNR(channel_index=[5], norm=False),
            
            
            
            
            
            
            
        }

        for key, metric in metrics.items():
            self.add_module(key, metric)
        return metrics

    def zero_one(self, x, y, dataL):
        pass
        mask = self.mask_generation(dataL, x.shape[-1], x.shape[0])
        x = (x + 1) / 2
        y = (y + 1) / 2
        x = x.masked_fill(mask.unsqueeze(1).expand(-1, x.shape[1], -1), 0)
        y = y.masked_fill(mask.unsqueeze(1).expand(-1, y.shape[1], -1), 0)
        return x, y

    def minus_one(self, x, y, dataL):
        pass
        mask = self.mask_generation(dataL, x.shape[-1], x.shape[0])
        x = x * 2 - 1
        y = y * 2 - 1
        x = x.masked_fill(mask.unsqueeze(1).expand(-1, x.shape[1], -1), 0)
        y = y.masked_fill(mask.unsqueeze(1).expand(-1, y.shape[1], -1), 0)
        return x, y

    def to_YUV(self, x, y, dataL):
        
        
        x = self.toYUV(x)
        y = self.toYUV(y)
        x = self.sensorProcessor(x)
        y = self.labelProcessor(y)
        return x, y

    def to_XYZ(self, x, y, dataL):
        
        
        x = self.finalLabelProcessor(x)
        y = self.finalLabelProcessor(y)
        x = self.toXYZ(x)
        y = self.toXYZ(y)
        
        return x, y

    def on_test_end(self):
        
        if os.getenv("LOCAL_RANK", "0") == "0" and os.getenv("NODE_RANK", "0") == "0":
            log_dir = self.logger.log_dir
            metrics = extract_metrics(log_dir)

            
            log_dir = log_dir.split("/")
            log_dir = "/".join(log_dir[:-1])
            log_dir = log_dir + "/baseline"
            
            if not os.path.exists(log_dir):
                print(cl.Fore.red + "- Baseline does not exist" + cl.Style.reset)
                return super().on_test_end()
            baseline_metrics = extract_metrics(log_dir)

            
            config = self.config.copy()

            
            for key, value in metrics.items():
                
                if key not in baseline_metrics or (
                    ("pearson" not in key)
                    and ("simVector" not in key)
                    and ("naive" not in key)
                ):
                    continue
                if "std" in key:
                    continue
                m = value[-1][1]
                bm = baseline_metrics[key][-1][1]

                positive_relation = True
                coefficient = 1
                if "naive" in key:
                    positive_relation = False
                    coefficient = -1

                if (m > bm) == positive_relation:
                    word = "^v^"
                    COLOR = cl.Fore.red
                else:
                    word = "@A@"
                    COLOR = cl.Fore.green
                if abs(bm) < 1e-7:
                    bm = 1e-7
                print(
                    COLOR
                    + f"{self.config['dataset']:5s} {word:5s} {key:40s} {m:>7.4f} with difference of {coefficient*(m-bm)/abs(bm)*100:>7.2f}% with original {bm:>7.4f}"
                    + cl.Style.reset
                )
            
            
            
        return super().on_test_end()

    def add_noise(self, original, noise, t):
        result = self.scheduler.add_noise(
            original_samples=original,
            noise=noise,
            timesteps=t,
        )
        
        
        
        
        
        
        
        

        return result

    def step_backward(
        self,
        original_input,
        estimate_noise,
        t,
        target_steps,
        get_x0=False,
        different_timestamp=True,
    ):
        batch_size = original_input.shape[0]
        channels = original_input.shape[1]
        result = original_input.clone().detach()
        
        

        if not different_timestamp:
            assert (t == t[0]).all(), "Not all timestamp are the same."
            temp = self.scheduler.step(
                model_output=estimate_noise,
                timestep=t[0].cpu(),
                sample=result,
                
            )
            
            
            
            
            return temp.prev_sample

        for i in range(batch_size):
            self.scheduler.set_timesteps(target_steps)
            
            temp = self.scheduler.step(
                model_output=estimate_noise[i].unsqueeze(0),
                timestep=t[i].cpu(),
                sample=result[i].unsqueeze(0),
                
            )
            
            
            
            
            result[i] = temp.prev_sample.squeeze(0)

        return result
