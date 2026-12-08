import glob
import math
import os
import random
import sys
from pathlib import Path
from typing import Union

import colored as cl
import numpy as np
import pytorch_lightning as pl
import torch
from scipy.spatial.transform import Rotation as R


def compute_error_scipy(pred_euler, target_euler, return_in_degrees=False):
    pass
    
    
    
    r_pred = R.from_euler("xyz", pred_euler)
    r_target = R.from_euler("xyz", target_euler)

    
    
    
    r_diff = r_target * r_pred.inv()

    
    
    errors_rad = r_diff.magnitude()
    if not return_in_degrees:
        return errors_rad

    errors_deg = np.rad2deg(errors_rad)
    return errors_deg


def set_seed(seed: int = 42, reproducibility: bool = True):
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(
        seed, workers=True
    )  

    if reproducibility:
        
        torch.set_float32_matmul_precision("highest")
        if hasattr(torch.backends.cudnn, "conv"):
            torch.backends.cudnn.conv.fp32_precision = "ieee"

        
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        torch.use_deterministic_algorithms(True)
    else:
        
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends.cudnn, "conv"):
            torch.backends.cudnn.conv.fp32_precision = "tf32"

        
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)
















def weight_finder(path: Union[str, Path]):
    if isinstance(path, str):
        path = Path(path)

    if not ("checckpoints" in path.parts):
        
        if not path.exists():
            print(cl.Style.red, f"Path {path} does not exist", cl.Style.reset)
            sys.exit()
        else:
            path = path / "checkpoints"

    
    files = glob.glob(str(path) + "/*")
    files = sorted(files)
    return files[0]


def find_closest_factors(n: int) -> tuple[int, int]:
    pass
    if n <= 0:
        raise ValueError("Input must be a positive integer.")

    
    start = int(math.sqrt(n))

    for i in range(start, 0, -1):
        if n % i == 0:
            
            
            factor1 = i
            factor2 = n // i
            return (factor1, factor2)

    
    return (1, n)
