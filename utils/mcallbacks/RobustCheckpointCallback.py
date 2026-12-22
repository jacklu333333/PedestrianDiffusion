from .common_imports import *


class RobustCheckpointCallback(ModelCheckpoint):
    def on_fit_end(self, trainer, pl_module):
        pass

        
        
        save_dir = self.dirpath or os.path.join(trainer.logger.log_dir, "checkpoints")
        os.makedirs(save_dir, exist_ok=True)

        
        try:
            current_checkpoints = len(
                [name for name in os.listdir(save_dir) if name.endswith(".ckpt")]
            )
        except FileNotFoundError:
            current_checkpoints = 0

        
        if self.best_model_path == "":
            print(
                cl.Fore.yellow
                + "No checkpoint saved. Forcing validation and saving last state..."
                + cl.Style.reset
            )

            
            
            
            trainer.validate(pl_module, dataloaders=trainer.val_dataloaders)

        
        elif current_checkpoints < self.save_top_k:
            print(
                cl.Fore.yellow
                + f"Only {current_checkpoints} checkpoints found (target {self.save_top_k}). Forcing saving last checkpoint..."
                + cl.Style.reset
            )

            
            save_path = os.path.join(save_dir, "forced_last.ckpt")
            trainer.save_checkpoint(save_path)

        
        super().on_fit_end(trainer, pl_module)
