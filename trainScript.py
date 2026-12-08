import argparse
import datetime
import json
import os
import socket
import stat
import traceback
from datetime import timedelta
from pathlib import Path

import colored as cl
import pytorch_lightning as pl
import torch
import torch.optim.swa_utils

torch.serialization.add_safe_globals([getattr, torch.optim.swa_utils.SWALR])
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    StochasticWeightAveraging,
)
from pytorch_lightning.strategies import DDPStrategy

import utils.mmodules as MYMODELs
from utils.mcallbacks import (
    MyProfStep,
    RobustCheckpointCallback,
    TelegramCallback,
    TimeFilterProgressBar,
    TrajectoryTestMetricsSummaryCallback,
    TrajectoryTestResultHandler,
    copyFileNLoadWeightLogger,
)
from utils.data import odomDataModule
from utils.parser import parse_arguments
from utils.utility import set_seed

SEED = 42
set_seed(SEED)


















def trainerConstructor(config=None, logger=None):
    
    if "original_batch_size" not in config:
        config["original_batch_size"] = config["batch_size"]

    
    
    world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
    config["batch_size"] = max(1, config["original_batch_size"] // world_size)
    
    
    
    

    trainer = pl.Trainer(
        
        
        
        accumulate_grad_batches=config["accumulate_grad_batches"],
        max_time=(
            timedelta(hours=5) if "RoNIN" in config["dataset"] else timedelta(hours=12)
        ),
        max_epochs=config.get("max_epochs"),
        limit_train_batches=config.get("limit_train_batches"),
        limit_val_batches=config.get("limit_val_batches"),
        limit_test_batches=config.get("limit_test_batches"),
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        strategy=DDPStrategy(find_unused_parameters=True),
        
        
        
        
        
        
        
        
        callbacks=[
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            EarlyStopping(
                
                monitor="metric_naive_distance_error_XY/val_mean",
                patience=10,
                mode="min",
                min_delta=1e-4,  
                verbose=True,
            ),
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            RobustCheckpointCallback(
                
                
                monitor="metric_naive_distance_error_XY/val_mean",
                filename="model_metric_naive_distance_error_XY_val{metric_naive_distance_error_XY/val_mean:05.8f}_step{step:02d}_epoch{epoch:02d}",
                save_top_k=3,
                mode="min",
                auto_insert_metric_name=False,
            ),
            TimeFilterProgressBar(
                bold_keywords=[
                    "loss_TimeSUM_acc/train_step",
                    "loss_TimeSIM_acc/train_step",
                    "loss_TimeSUM_gyr/train_step",
                    "loss_TimeSIM_gyr/train_step",
                    
                    
                ],
                keep_keywords=[
                    "acc_pos",
                    "gyr_pos",
                    "v_num",
                    "loss",
                    "time_sim",
                    "freq_sim",
                    "regularization",
                ],
                remove_keywords=["train_epoch", "metric"],
            ),
            copyFileNLoadWeightLogger(main_file_name=Path(__file__).name),
            
            
            
            
            
            TrajectoryTestResultHandler(
                video_rendering=config["video_rendering"],
                sampling_rate=config["sampling_rate"],
            ),
            TrajectoryTestMetricsSummaryCallback(),
        ],
        logger=logger,
        sync_batchnorm=True,
        gradient_clip_val=config["gradient_clip_val"],
        gradient_clip_algorithm=config["gradient_clip_algorithm"],
        
        check_val_every_n_epoch=config["check_val_every_n_epoch"],
        
        
        num_sanity_val_steps=1,
        detect_anomaly=False,
    )
    return trainer


if __name__ == "__main__":
    try:
        config = parse_arguments()

        name = f'diffusion_{config["dataset"]}'
        if config["model"].lower() != "inertialBridgemodule":
            name = f'diffusion_{config["dataset"]}_{config["inference_method"]}'

        logger = pl.loggers.TensorBoardLogger(
            f"logs_PDFamily/{config['model']}",
            name=name,
        )

        dm = odomDataModule(
            config=config,
            data_dir="./datasets/" + config["dataset"],
        )
        model = getattr(MYMODELs, config["model"])(config=config)


        trainer = trainerConstructor(config=config, logger=logger)

        if config["lr_finder"]:
            tuner = pl.tuner.tuning.Tuner(trainer)
            
            lr_finder = tuner.lr_find(
                model,
                dm,
                min_lr=1e-10,
                max_lr=1e-2,
                mode="exponential",
                update_attr=True,
                attr_name="lr",
            )
        if int(trainer.global_rank) == 0:
            
            if not os.path.exists(logger.log_dir):
                os.makedirs(logger.log_dir)

            if config["lr_finder"]:
                fig = lr_finder.plot(suggest=True)
                fig.savefig(logger.log_dir + "/lr_finder.png")

        trainer.fit(
            model,
            dm,
            ckpt_path=(
                config["base_weight_path"] if config["base_weight_path"] != "" else None
            ),
        )

        print(
            cl.Fore.green
            + f"Complete ! Rank {trainer.global_rank+1}/{trainer.world_size} Initial Training"
            + cl.Style.reset
        )
        if config["dual_stage"]:
            trainer.test(model, dm, ckpt_path="best")
            
            latest_ckpt_path = trainer.checkpoint_callback.best_model_path
            del model, trainer
            logger = pl.loggers.TensorBoardLogger(
                f"logs_PDFamily/{config['model']}",
                name=name,
                version=logger.log_dir.split("/")[-1] + "/second_stage",
            )
            config["train_phase"] = "finetune"
            
            config["base_weight_path"] = latest_ckpt_path
            model = getattr(MYMODELs, config["model"])(config=config)
            trainer = trainerConstructor(config=config, logger=logger)

            trainer.fit(
                model=model,
                datamodule=dm,
            )
            print(
                cl.Fore.green
                + f"Complete ! Rank {trainer.global_rank+1}/{trainer.world_size} finetuning"
                + cl.Style.reset
            )
        trainer.test(model, dm, ckpt_path="best")
        print(
            cl.Fore.green
            + f"Complete ! Rank {trainer.global_rank+1}/{trainer.world_size} Testing"
            + cl.Style.reset
        )
    except Exception as e:
        print(cl.Fore.red, e, cl.Style.reset)
        traceback.print_exc()
    finally:
        if int(trainer.global_rank) == 0:
            file_name = f"diffusion_{socket.gethostname()}.log"
            if os.path.exists(file_name):
                os.system(f"cp {file_name} {logger.log_dir}")
                os.chmod(
                    os.path.join(logger.log_dir, f"{file_name}"),
                    stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH,
                )
            
