import json
import math

import colored as cl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from scipy.spatial.transform import Rotation


class mModule(nn.Module):
    pass

    def __init__(self, config, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.config = config
        for k, v in config.items():
            setattr(self, k, v)

    
    
    
    
    
    def should_apply(self):
        return torch.rand(1).item() < self.probability


class rotationNoise(mModule):
    pass

    def __init__(self, config):
        super(rotationNoise, self).__init__(config)

    def genRotationMatrix(self, yaw, pitch, roll):
        pass
        
        Rz = torch.tensor(
            [
                [torch.cos(yaw), -torch.sin(yaw), 0],
                [torch.sin(yaw), torch.cos(yaw), 0],
                [0, 0, 1],
            ]
        )
        
        Ry = torch.tensor(
            [
                [torch.cos(pitch), 0, torch.sin(pitch)],
                [0, 1, 0],
                [-torch.sin(pitch), 0, torch.cos(pitch)],
            ]
        )
        
        Rx = torch.tensor(
            [
                [1, 0, 0],
                [0, torch.cos(roll), -torch.sin(roll)],
                [0, torch.sin(roll), torch.cos(roll)],
            ]
        )
        return Rz @ Ry @ Rx

    def forward_with_parameters(self, data, parameter):
        
        
        
        
        x, y = data

        if self.mode == "random":
            
            yaw = parameter[0] * 2 * torch.pi
            pitch = parameter[1] * 2 * torch.pi
            roll = parameter[2] * 2 * torch.pi
        elif self.mode == "axis":
            raise NotImplementedError(
                "axis mode is not implemented for rotationNoise with parameters"
            )
        elif self.mode == "XY":
            yaw = parameter[0] * 2 * torch.pi
            
            pitch = torch.zeros(1)
            roll = torch.zeros(1)
        elif self.mode == "wabble":
            raise NotImplementedError(
                "wabble mode is not implemented for rotationNoise with parameters"
            )
        else:
            raise ValueError("mode should be random, axis, XY, wabble")

        R = self.genRotationMatrix(yaw, pitch, roll).to(x.device)

        
        
        
        
        
        
        
        observation = []
        for i in range(0, x.shape[0], 3):
            observation.append(R @ x[i : i + 3])
        observation = torch.cat(observation, dim=0)

        if self.label_transform:
            newVel = y.clone().detach()
            for i in range(0, y.shape[0], 3):
                newVel[i : i + 3] = R @ y[i : i + 3]
            
        else:
            newVel = y.clone()

        assert (
            observation.shape == x.shape
        ), f"observation shape {observation.shape} does not match x shape {x.shape}"
        assert (
            newVel.shape == y.shape
        ), f"newVel shape {newVel.shape} does not match y shape {y.shape}"
        
        return observation, newVel

    def forward(self, data):
        if not self.should_apply():
            return data
        
        x, y = data
        assert x.dim() == 2, "Input x should be a 2D tensor"
        assert y.dim() == 2, "Input y should be a 2D tensor"
        
        
        
        assert (
            x.shape[0] % 3 == 0
        ), "Input x should have a number of columns that is a multiple of 3"

        if self.mode == "random":
            
            yaw = torch.rand(1) * 2 * torch.pi
            pitch = torch.rand(1) * 2 * torch.pi
            roll = torch.rand(1) * 2 * torch.pi
        elif self.mode == "axis":
            yaw = torch.randint(0, 4, (1,)) * torch.pi / 2
            pitch = torch.randint(0, 4, (1,)) * torch.pi / 2
            roll = torch.randint(0, 4, (1,)) * torch.pi / 2
        elif self.mode == "XY":
            yaw = torch.rand(1) * 2 * torch.pi
            
            pitch = torch.zeros(1)
            roll = torch.zeros(1)
        elif self.mode == "wabble":
            
            
            
            mean = torch.zeros(1)
            std = torch.ones(1) / 3
            yaw = self.degree / 180 * torch.normal(mean=mean, std=std) * torch.pi / 2
            pitch = self.degree / 180 * torch.normal(mean=mean, std=std) * torch.pi / 2
            roll = self.degree / 180 * torch.normal(mean=mean, std=std) * torch.pi / 2
        elif self.mode == "wabble_XY":
            
            
            
            mean = torch.zeros(1)
            std = torch.ones(1) / 3
            yaw = torch.zeros(1)
            pitch = self.degree / 180 * torch.normal(mean=mean, std=std) * torch.pi / 2
            roll = self.degree / 180 * torch.normal(mean=mean, std=std) * torch.pi / 2
        else:
            raise ValueError("mode should be random, axis, XY, wabble")

        R = self.genRotationMatrix(yaw, pitch, roll).to(x.device)

        
        
        
        
        
        
        
        observation = []
        for i in range(0, x.shape[0], 3):
            observation.append(R @ x[i : i + 3])
        observation = torch.cat(observation, dim=0)

        if self.label_transform:
            newVel = y.clone().detach()
            for i in range(0, y.shape[0], 3):
                newVel[i : i + 3] = R @ y[i : i + 3]
            
        else:
            newVel = y.clone()

        assert (
            observation.shape == x.shape
        ), f"observation shape {observation.shape} does not match x shape {x.shape}"
        assert (
            newVel.shape == y.shape
        ), f"newVel shape {newVel.shape} does not match y shape {y.shape}"
        
        return observation, newVel



class gaussianNoise(mModule):
    pass

    def __init__(self, config):
        super(gaussianNoise, self).__init__(config)

    def forward(self, data):
        if not self.should_apply():
            return data

        x, y = data
        
        acc = x[:3]
        gyr = x[3:6]
        

        
        
        
        acc = torch.normal(mean=acc, std=self.accNoise)
        gyr = torch.normal(mean=gyr, std=self.gyrNoise)
        

        
        return torch.cat([acc, gyr], dim=0), y


class scaleNoise(mModule):
    pass

    def __init__(self, config):
        super(scaleNoise, self).__init__(config)

    def forward(self, data):
        if not self.should_apply():
            return data

        

        x, y = data
        
        acc = x[:3]
        gyr = x[3:6]
        

        
        acc *= (
            torch.normal(
                mean=torch.tensor([1.0] * 3), std=torch.tensor([self.accNoise / 3] * 3)
            )
            .reshape(3, 1)
            .to(x.device)
        )

        gyr *= (
            torch.normal(
                mean=torch.tensor([1.0] * 3), std=torch.tensor([self.gyrNoise / 3] * 3)
            )
            .reshape(3, 1)
            .to(x.device)
        )
        
        
        
        
        
        
        
        

        
        
        

        
        return torch.cat([acc, gyr], dim=0), y


class shiftNoise(mModule):
    pass

    def __init__(self, config):
        super(shiftNoise, self).__init__(config)

    def forward(self, data):
        if not self.should_apply():
            return data
        

        x, y = data
        
        acc = x[:3]
        gyr = x[3:6]
        

        
        acc += (
            torch.normal(
                mean=torch.tensor([0.0] * 3), std=torch.tensor([self.accNoise / 3] * 3)
            )
            .reshape(3, 1)
            .to(x.device)
        )
        gyr += (
            torch.normal(
                mean=torch.tensor([0.0] * 3), std=torch.tensor([self.gyrNoise / 3] * 3)
            )
            .reshape(3, 1)
            .to(x.device)
        )
        
        
        
        
        
        
        
        

        
        
        

        
        return torch.cat([acc, gyr], dim=0), y


class axisMasking(mModule):
    pass

    def __init__(self, config):
        super(axisMasking, self).__init__(config)

    def forward(self, data):
        if not self.should_apply():
            return data
        

        x, y = data
        
        acc = x[:3].clone()
        gyr = x[3:6].clone()
        mag = x[6:].clone()

        
        mask_number = torch.randint(0, self.max_channel + 1, (1,)).item()
        mask = torch.randperm(3)[:mask_number]
        acc[mask] = torch.zeros_like(acc[mask])
        gyr[mask] = torch.zeros_like(gyr[mask])
        mag[mask] = torch.zeros_like(mag[mask])

        newVel = y.clone()
        newVel[mask] = torch.zeros_like(newVel[mask])

        return torch.cat([acc, gyr, mag], dim=0), newVel
        


class speedMasking(mModule):
    pass

    def __init__(self, config):
        super(speedMasking, self).__init__(config)

    def masker(self, y):
        
        mask = torch.where(torch.norm(y, dim=0) > self.config["threshold"])
        
        if len(mask[0]) == 0:
            mask = y.shape[1]
        else:
            mask = mask[0][0]

        maskVel = y.clone()
        maskVel[:, :mask] = torch.zeros_like(maskVel[:, :mask])

        return maskVel

    def forward(self, data):
        if not self.should_apply():
            return data
        

        x, y = data
        newX = x.clone()
        newX[6:] = self.masker(newX[6:])
        newY = self.masker(y)

        return newX, newY


class keepSensorData(mModule):
    def __init__(self, config):
        super(keepSensorData, self).__init__(config)
        self.keepAcc = "acc" in self.config["keepSensor"]
        self.keepGyr = "gyr" in self.config["keepSensor"]
        self.keepMag = "Mag" in self.config["keepSensor"]

    def forward(self, data):
        x, y = data
        acc = x[0][:3]
        gyr = x[0][3:6]
        mag = x[0][6:]

        if not self.keepAcc:
            acc = torch.zeros_like(acc)
        if not self.keepGyr:
            gyr = torch.zeros_like(gyr)
        if not self.keepMag:
            mag = torch.zeros_like(mag)

        newX = torch.cat([acc, gyr, mag], dim=0)

        return newX, y


class trnasformBatch(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        
        
        self.transform = nn.Sequential(
            
            scaleNoise(self.config["scaleNoise"]),
            shiftNoise(self.config["shiftNoise"]),
            gaussianNoise(self.config["gaussianNoise"]),
            rotationNoise(self.config["rotationNoise"]),
            axisMasking(self.config["axisMasking"]),
        )

    def forward(self, batch):
        x, y = batch
        result_x = x.clone()
        result_y = y.clone()

        for i in range(x.shape[0]):
            result_x[i], result_y[i] = self.transform((result_x[i], result_y[i]))

        return (result_x, result_y)


class IMUToYUV(nn.Module):
    pass

    def __init__(self):
        super(IMUToYUV, self).__init__()
        self.esp = 1e-6

    def xyz_to_yuv(self, tri_axis_measurement):
        x, y, z = (
            tri_axis_measurement[:, 0],
            tri_axis_measurement[:, 1],
            tri_axis_measurement[:, 2],
        )
        
        
        
        Y = torch.sqrt(x**2 + y**2 + z**2)
        U = torch.atan2(y, z)
        V = torch.atan2(x, torch.sqrt(z**2 + y**2))

        
        
        

        assert torch.isfinite(Y).all(), "Y is not finite"
        assert torch.isfinite(U).all(), "U is not finite"
        assert torch.isfinite(V).all(), "V is not finite"

        YUV = torch.stack((Y, U, V), dim=1)
        return YUV

    def forward(self, x):
        
        acc_YUV = self.xyz_to_yuv(x[:, 0:3, :])

        
        gyr_YUV = self.xyz_to_yuv(x[:, 3:6, :])

        
        YUV = torch.cat((acc_YUV, gyr_YUV), dim=1)

        return YUV


class YUVToIMU(nn.Module):
    pass

    def __init__(self):
        super(YUVToIMU, self).__init__()
        self.esp = 1e-6

    def yuv_to_xyz(self, yuv_measurement):
        Y, U, V = (
            yuv_measurement[:, 0],
            yuv_measurement[:, 1],
            yuv_measurement[:, 2],
        )
        
        
        

        
        

        x = Y * torch.sin(V)
        y = Y * torch.cos(V) * torch.sin(U)
        z = Y * torch.cos(V) * torch.cos(U)

        
        assert torch.isfinite(x).all(), "nan in x"
        assert torch.isfinite(y).all(), "nan in y"
        assert torch.isfinite(z).all(), "nan in z"

        XYZ = torch.stack((x, y, z), dim=1)

        return XYZ

    def forward(self, yuv):
        
        acc = self.yuv_to_xyz(yuv[:, 0:3, :])

        
        gyr = self.yuv_to_xyz(yuv[:, 3:6, :])

        
        imu = torch.cat((acc, gyr), dim=1)

        return imu


class SensorNormalizer(nn.Module):
    def __init__(self, mode="mean_std"):
        super(SensorNormalizer, self).__init__()
        assert mode in [
            "mean_std",
            "min_max",
            "max",
        ], "Mode must be 'mean_std', 'min_max' or 'max'"
        self.mode = mode

    def forward(self, x, mask):
        
        batch_size, _, time_series = x.shape

        
        x = x.view(batch_size, 2, 3, time_series)  

        if self.mode == "mean_std":
            
            mean = x.mean(dim=(2, 3), keepdim=True)
            std = x.std(dim=(2, 3), keepdim=True)
            x_normalized = (x - mean) / std
        elif self.mode == "min_max":
            
            min_val = x.min(dim=(2, 3), keepdim=True)[0]
            max_val = x.max(dim=(2, 3), keepdim=True)[0]
            x_normalized = (x - min_val) / (max_val - min_val)
        elif self.mode == "max":
            
            max_val = x.abs().max(dim=(2, 3), keepdim=True)[0]
            x_normalized = x / max_val
        else:
            raise ValueError("Mode must be 'mean_std', 'min_max' or 'max'")

        
        x_normalized = x_normalized.view(batch_size, 6, time_series)
        x_normalized = x_normalized.masked_fill(
            mask.unsqueeze(1).expand(-1, x_normalized.shape[1], -1), 0
        )

        return x_normalized


class IMUToIntensityQuaternion(nn.Module):
    pass

    def __init__(self):
        super(IMUToIntensityQuaternion, self).__init__()

    def xyz_to_intensity_quaternion(self, tri_axis_measurement):
        x, y, z = (
            tri_axis_measurement[:, 0],
            tri_axis_measurement[:, 1],
            tri_axis_measurement[:, 2],
        )
        intensity = tri_axis_measurement.norm(dim=1, keepdim=True)
        quaternion = tri_axis_measurement
        quaternion = F.normalize(quaternion, p=2, dim=1)
        return torch.cat((intensity, quaternion), dim=1)

    def forward(self, x):
        acc_intensity_quaternion = self.xyz_to_intensity_quaternion(x[:, 0:3, :])
        gyr_intensity_quaternion = self.xyz_to_intensity_quaternion(x[:, 3:6, :])
        intensity_quaternion = torch.cat(
            (acc_intensity_quaternion, gyr_intensity_quaternion), dim=1
        )
        return intensity_quaternion


class IntensityQuaternionToIMU(nn.Module):
    pass

    def __init__(self):
        super(IntensityQuaternionToIMU, self).__init__()

    def intensity_quaternion_to_xyz(self, intensity_quaternion):
        intensity = intensity_quaternion[:, 0]
        quaternion = intensity_quaternion[:, 1:4]
        xyz = quaternion * intensity.unsqueeze(1)
        return xyz

    def forward(self, x):
        acc_xyz = self.intensity_quaternion_to_xyz(x[:, 0:4, :])
        gyr_xyz = self.intensity_quaternion_to_xyz(x[:, 4:8, :])
        xyz = torch.cat((acc_xyz, gyr_xyz), dim=1)
        return xyz


class TimeNormalization(nn.Module):
    def __init__(self, path: str):
        super(TimeNormalization, self).__init__()
        self.df = pd.read_csv(path)
        self.imu_mean = (
            torch.from_numpy(self.df[["acc_mean", "gyr_mean"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )
        self.imu_std = (
            torch.from_numpy(self.df[["acc_std", "gyr_std"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )
        self.label_mean = (
            torch.from_numpy(self.df[["l_acc_mean", "l_gyr_mean"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )
        self.label_std = (
            torch.from_numpy(self.df[["l_acc_std", "l_gyr_std"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )

        
        self.imu_std[self.imu_std == 0] = 1
        self.label_std[self.label_std == 0] = 1

        
        self._scale = 1

    def forward(self, x, y, L):
        Batch, Channel, Time = x.shape

        x = (x - self.imu_mean.to(x.device)) / self.imu_std.to(x.device) / self._scale
        y = (
            (y - self.label_mean.to(y.device))
            / self.label_std.to(y.device)
            / self._scale
        )

        mask = torch.arange(Time).expand(Batch, Time).to(L.device)
        mask = mask < L.unsqueeze(1)
        mask = torch.logical_not(mask)
        x = x.masked_fill(mask.unsqueeze(1).expand(-1, Channel, -1), 0)
        y = y.masked_fill(mask.unsqueeze(1).expand(-1, Channel, -1), 0)

        return x.float().clamp(-1, 1), y.float().clamp(-1, 1)


class TimeDenormalization(nn.Module):
    def __init__(self, path: str):
        super(TimeDenormalization, self).__init__()
        self.df = pd.read_csv(path)
        self.imu_mean = (
            torch.from_numpy(self.df[["acc_mean", "gyr_mean"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )
        self.imu_std = (
            torch.from_numpy(self.df[["acc_std", "gyr_std"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )
        self.label_mean = (
            torch.from_numpy(self.df[["l_acc_mean", "l_gyr_mean"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )
        self.label_std = (
            torch.from_numpy(self.df[["l_acc_std", "l_gyr_std"]].to_numpy())
            .view(2, 1)
            .expand(-1, 3)
            .reshape(-1, 6, 1)
        )

        
        self.imu_std[self.imu_std == 0] = 1
        self.label_std[self.label_std == 0] = 1
        
        self._scale = 1

    def forward(self, x, y, L):
        Batch, Channel, Time = x.shape
        x = x.clip(-1, 1)

        x = x * self._scale * self.imu_std.to(x.device) + self.imu_mean.to(x.device)
        y = y * self._scale * self.label_std.to(y.device) + self.label_mean.to(y.device)

        mask = torch.arange(Time).expand(Batch, Time).to(L.device)
        mask = mask < L.unsqueeze(1)
        mask = torch.logical_not(mask)

        x = x.masked_fill(mask.unsqueeze(1).expand(-1, Channel, -1), 0)
        y = y.masked_fill(mask.unsqueeze(1).expand(-1, Channel, -1), 0)

        return x.float(), y.float()


class FreqNormalization(nn.Module):
    def __init__(self, path: str):
        super(FreqNormalization, self).__init__()
        self.df = pd.read_csv(path)
        self.imu_acc_mean = torch.from_numpy(self.df["imu_acc_mean"].to_numpy()).view(
            -1, 1
        )
        self.imu_acc_std = torch.from_numpy(self.df["imu_acc_std"].to_numpy()).view(
            -1, 1
        )
        self.label_acc_mean = torch.from_numpy(
            self.df["label_acc_mean"].to_numpy()
        ).view(-1, 1)
        self.label_acc_std = torch.from_numpy(self.df["label_acc_std"].to_numpy()).view(
            -1, 1
        )

        self.imu_gyr_mean = torch.from_numpy(self.df["imu_gyr_mean"].to_numpy()).view(
            -1, 1
        )
        self.imu_gyr_std = torch.from_numpy(self.df["imu_gyr_std"].to_numpy()).view(
            -1, 1
        )
        self.label_gyr_mean = torch.from_numpy(
            self.df["label_gyr_mean"].to_numpy()
        ).view(-1, 1)
        self.label_gyr_std = torch.from_numpy(self.df["label_gyr_std"].to_numpy()).view(
            -1, 1
        )

        
        self.imu_acc_std[self.imu_acc_std == 0] = 1
        self.label_acc_std[self.label_acc_std == 0] = 1

        self.imu_gyr_std[self.imu_gyr_std == 0] = 1
        self.label_gyr_std[self.label_gyr_std == 0] = 1

        
        self._scale = 1

    def forward(self, x, y):
        Batch, Channel, Freq, Time, Image = x.shape

        x_acc = rearrange(x[:, : Channel // 2], "b c f t i -> (c f i) (b t)")
        x_gyr = rearrange(x[:, Channel // 2 :], "b c f t i -> (c f i) (b t)")

        x_acc = (
            (x_acc - self.imu_acc_mean.to(x.device))
            / self.imu_acc_std.to(x.device)
            / self._scale
        )
        x_gyr = (
            (x_gyr - self.imu_gyr_mean.to(x.device))
            / self.imu_gyr_std.to(x.device)
            / self._scale
        )
        x_acc = rearrange(
            x_acc,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )
        x_gyr = rearrange(
            x_gyr,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )

        x = torch.cat([x_acc, x_gyr], dim=1).clamp(-1, 1)

        y_acc = rearrange(y[:, : Channel // 2], "b c f t i -> (c f i) (b t)")
        y_gyr = rearrange(y[:, Channel // 2 :], "b c f t i -> (c f i) (b t)")
        y_acc = (
            (y_acc - self.label_acc_mean.to(y.device))
            / self.label_acc_std.to(y.device)
            / self._scale
        )
        y_gyr = (
            (y_gyr - self.label_gyr_mean.to(y.device))
            / self.label_gyr_std.to(y.device)
            / self._scale
        )
        y_acc = rearrange(
            y_acc,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )
        y_gyr = rearrange(
            y_gyr,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )
        y = torch.cat([y_acc, y_gyr], dim=1).clamp(-1, 1)

        return x.float(), y.float()


class FreqDenormalization(nn.Module):
    def __init__(self, path: str):
        super(FreqDenormalization, self).__init__()
        self.df = pd.read_csv(path)
        self.imu_acc_mean = torch.from_numpy(self.df["imu_acc_mean"].to_numpy()).view(
            -1, 1
        )
        self.imu_acc_std = torch.from_numpy(self.df["imu_acc_std"].to_numpy()).view(
            -1, 1
        )
        self.label_acc_mean = torch.from_numpy(
            self.df["label_acc_mean"].to_numpy()
        ).view(-1, 1)
        self.label_acc_std = torch.from_numpy(self.df["label_acc_std"].to_numpy()).view(
            -1, 1
        )

        self.imu_gyr_mean = torch.from_numpy(self.df["imu_gyr_mean"].to_numpy()).view(
            -1, 1
        )
        self.imu_gyr_std = torch.from_numpy(self.df["imu_gyr_std"].to_numpy()).view(
            -1, 1
        )
        self.label_gyr_mean = torch.from_numpy(
            self.df["label_gyr_mean"].to_numpy()
        ).view(-1, 1)
        self.label_gyr_std = torch.from_numpy(self.df["label_gyr_std"].to_numpy()).view(
            -1, 1
        )

        
        self.imu_acc_std[self.imu_acc_std == 0] = 1
        self.label_acc_std[self.label_acc_std == 0] = 1

        self.imu_gyr_std[self.imu_gyr_std == 0] = 1
        self.label_gyr_std[self.label_gyr_std == 0] = 1

        
        self._scale = 1

    def forward(self, x, y):
        Batch, Channel, Freq, Time, Image = x.shape
        x = x.clip(-1, 1)

        x_acc = rearrange(x[:, : Channel // 2], "b c f t i -> (c f i) (b t)")
        x_gyr = rearrange(x[:, Channel // 2 :], "b c f t i -> (c f i) (b t)")

        x_acc = x_acc * self._scale * self.imu_acc_std.to(
            x.device
        ) + self.imu_acc_mean.to(x.device)
        x_gyr = x_gyr * self._scale * self.imu_gyr_std.to(
            x.device
        ) + self.imu_gyr_mean.to(x.device)

        x_acc = rearrange(
            x_acc,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )
        x_gyr = rearrange(
            x_gyr,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )
        x = torch.cat([x_acc, x_gyr], dim=1)

        y_acc = rearrange(y[:, : Channel // 2], "b c f t i -> (c f i) (b t)")
        y_gyr = rearrange(y[:, Channel // 2 :], "b c f t i -> (c f i) (b t)")
        y_acc = y_acc * self._scale * self.label_acc_std.to(
            y.device
        ) + self.label_acc_mean.to(y.device)
        y_gyr = y_gyr * self._scale * self.label_gyr_std.to(
            y.device
        ) + self.label_gyr_mean.to(y.device)
        y_acc = rearrange(
            y_acc,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )
        y_gyr = rearrange(
            y_gyr,
            "(c f i) (b t) -> b c f t i",
            b=Batch,
            c=Channel // 2,
            f=Freq,
            t=Time,
            i=Image,
        )
        y = torch.cat([y_acc, y_gyr], dim=1)
        return x.float(), y.float()


class TFConverterBase(nn.Module):
    def __init__(self, n_fft):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = 14
        self.win_length = n_fft
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)


class Time2Frequency(TFConverterBase):
    def __init__(self, n_fft):
        super(Time2Frequency, self).__init__(n_fft)

    def forward(self, waveforms):
        waveformX, waveformY = waveforms

        
        freqDomainX = torch.stft(
            waveformX,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
            pad_mode="constant",
            
            
        )
        freqDomainY = torch.stft(
            waveformY,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
            pad_mode="constant",
            
            
        )

        freqDomainX = torch.view_as_real(freqDomainX)
        freqDomainY = torch.view_as_real(freqDomainY)

        return freqDomainX, freqDomainY


class batchTimeToFrequency(TFConverterBase):
    def __init__(self, n_fft):
        super(batchTimeToFrequency, self).__init__(n_fft)

    def stft_fn(self, waveform):
        return torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
            pad_mode="constant",
        )

    def forward(self, waveform):
        shapes = list(waveform.shape)
        timeseries = shapes[-1]

        
        freqDomain = torch.vmap(torch.vmap(self.stft_fn))(waveform)  

        merged = torch.view_as_real(freqDomain)
        assert torch.isfinite(merged).all(), "NaN or Inf in the frequency domain"

        return merged


class batchFrequencyToTime(TFConverterBase):
    def __init__(self, output_length, n_fft):
        super(batchFrequencyToTime, self).__init__(n_fft)
        self.output_length = output_length

    def istft_fn(self, x):
        return torch.istft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            length=self.output_length,
        )

    def forward(self, merged):
        shapes = merged.shape
        freq, time = shapes[-3], shapes[-2]
        
        freqDomain = torch.view_as_complex(merged.contiguous())
        waveform = torch.vmap(torch.vmap(self.istft_fn))(freqDomain)  

        ind = waveform == torch.inf
        if ind.any():
            print(cl.Fore.RED + "Inf exists in waveform" + cl.Style.reset)
            
            

        ind = waveform == -torch.inf
        if ind.any():
            print(cl.Fore.RED + "-Inf exists in waveform" + cl.Style.reset)
            

        ind = torch.isnan(waveform)
        if ind.any():
            print(cl.Fore.RED + "NaN exists in waveform" + cl.Style.reset)
            

        waveform = torch.nan_to_num(
            waveform,
            nan=0.0,
            posinf=torch.finfo(waveform.dtype).max,
            neginf=torch.finfo(waveform.dtype).min,
        )
        return waveform


class observationBase(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min = (torch.finfo(torch.float32).tiny) ** 0.25
        self.pre_scale = 1e6
        
        self.scale = torch.log2(torch.tensor(self.min)).abs()
        
        

    def forward(self, x):
        raise NotImplementedError


class toObservation(observationBase):
    def forward(self, x):
        x = x.to(torch.float64)
        batch_size, channels, frequency, time, image = x.shape
        x = x.reshape(batch_size * channels, frequency, time, image)
        x = torch.view_as_complex(x.contiguous())

        
        magnitude = torch.abs(x)
        angle = torch.angle(x)

        
        magnitude = torch.log2(magnitude * self.pre_scale + self.min) / self.scale
        
        angle = angle / torch.pi

        out = torch.stack([magnitude, angle], dim=-1)
        out = out.reshape(batch_size, channels, frequency, time, image)
        assert torch.isfinite(out).all(), "NaN or Inf in the observation space"
        return out.to(torch.float32)


class deObservation(observationBase):
    def forward(self, x):
        x = x.to(torch.float64)
        magnitude = x[..., 0]
        angle = x[..., 1]

        
        magnitude = 2 ** (magnitude * self.scale + self.min) / self.pre_scale
        
        angle = angle * torch.pi

        out = magnitude * torch.exp(1j * angle)
        out = torch.view_as_real(out)
        assert torch.isfinite(out).all(), "NaN or Inf in the observation space"
        return out.to(torch.float32)


class videoTransform(nn.Module):
    pass

    def __init__(self, image_transform):
        super(videoTransform, self).__init__()
        self.image_transform = image_transform
        
        
        
        if self.image_transform is not None:
            if "rotationNoise" in image_transform._modules:
                self.rotationNoise = image_transform._modules["rotationNoise"]
                del image_transform._modules["rotationNoise"]

    def forward(self, batch):
        pass
        x, y = batch
        assert x.dim() == 3, "Input x should be in (frame, channel, time) format"
        assert y.dim() == 3, "Input y should be in (frame, channel, time) format"

        if hasattr(self, "rotationNoise"):
            parameters = torch.rand(3)
            
            frames = [
                
                self.rotationNoise(frame, parameters)
                for frame in zip(x, y)
            ]
            x = torch.stack([frame[0] for frame in frames], dim=0)
            y = torch.stack([frame[1] for frame in frames], dim=0)
        else:
            x, y = x, y

        if self.image_transform is None:
            return x, y

        
        transformed_frames = [self.image_transform(frame) for frame in zip(x, y)]

        x = torch.stack([frame[0] for frame in transformed_frames], dim=0)
        y = torch.stack([frame[1] for frame in transformed_frames], dim=0)
        return x, y


class batchNormalizeQuaternion(nn.Module):
    pass

    def __init__(self, epsilon=1e-7):
        super(batchNormalizeQuaternion, self).__init__()
        self.epsilon = epsilon

    def forward(self, y):
        
        norm = torch.norm(y[:, 3:7], p=2, dim=1, keepdim=True)
        norm = torch.clamp(norm, min=self.epsilon)  
        normalized_y = y[:, 3:7] / norm
        new_y = y.clone()
        new_y[:, 3:7] = normalized_y
        
        
        assert torch.all(
            (new_y[:, 3:7] >= -1) & (new_y[:, 3:7] <= 1)
        ), "Quaternion values out of range [-1, 1]"

        return new_y


class batchNormalizeSensor(nn.Module):
    pass

    def __init__(
        self,
        acc_mean=0,
        acc_std=16 * 9.81,
        gyr_mean=0,
        gyr_std=2000 / 180 * torch.pi,
        epsilon=1,
    ):
        super(batchNormalizeSensor, self).__init__()
        self.epsilon = epsilon
        
        self.acc_mean = acc_mean
        self.acc_std = acc_std
        self.gyr_mean = gyr_mean
        self.gyr_std = gyr_std

    def forward(self, x):
        
        new_x = x.clone()
        new_x[:, 0:3] = (x[:, 0:3] - self.acc_mean) / self.acc_std
        new_x[:, 3:6] = (x[:, 3:6] - self.gyr_mean) / self.gyr_std
        
        
        
        
        
        
        
        
        
        
        
        
        return new_x
        


class batchDenormalizeSensor(batchNormalizeSensor):
    pass

    def forward(self, x):
        new_x = x.clone()
        new_x[:, 0:3] = x[:, 0:3] * self.acc_std + self.acc_mean
        new_x[:, 3:6] = x[:, 3:6] * self.gyr_std + self.gyr_mean
        
        
        
        
        
        
        

        assert torch.isfinite(new_x).all(), "NaN or Inf in denormalized sensor data"
        return new_x


class bathNormalizeRelativePosNOri(nn.Module):
    pass

    def __init__(self, mean=0, std=50.0, ori_mean=0, ori_std=1, epsilon=1):
        super(bathNormalizeRelativePosNOri, self).__init__()
        self.epsilon = epsilon
        self.mean = mean
        self.std = std
        self.ori_mean = ori_mean
        self.ori_std = ori_std

    def forward(self, y):
        
        new_y = y.clone()
        new_y[:, 0:3] = (y[:, 0:3] - self.mean) / self.std
        new_y[:, 3:] = (y[:, 3:] - self.ori_mean) / self.ori_std
        
        
        
        
        
        
        
        
        
        
        
        return new_y


class batchDenormalizeRelativePosNOri(bathNormalizeRelativePosNOri):
    pass

    def forward(self, y):
        
        new_y = y.clone()
        new_y[:, 0:3] = y[:, 0:3] * self.std + self.mean
        new_y[:, 3:] = y[:, 3:] * self.ori_std + self.ori_mean
        
        
        
        
        
        
        

        assert torch.isfinite(
            new_y
        ).all(), "NaN or Inf in denormalized relative position data"
        return new_y


class batchAddQuatChannel4Sensor(nn.Module):
    pass

    def __init__(self):
        super(batchAddQuatChannel4Sensor, self).__init__()

    def forward(self, x):
        
        batch, _, length = x.shape
        device = x.device
        quat_channel = torch.zeros((batch, 1, length), device=device)
        x_with_quat = torch.cat((x, quat_channel), dim=1)
        return x_with_quat
        


def integrate_orientation(angular_velocity, dt, initial_orientation=None, epsilon=1e-7):
    pass
    isTensor = False
    if isinstance(angular_velocity, torch.Tensor):
        angular_velocity = angular_velocity.cpu().numpy()
        isTensor = True
    N = angular_velocity.shape[1]
    orientations = []

    
    current_orientation = initial_orientation or Rotation.identity()
    orientations.append(current_orientation)

    for i in range(N):
        omega = angular_velocity[:, i]
        norm_omega = np.linalg.norm(omega)

        
        if norm_omega > epsilon:
            axis = omega / (norm_omega + epsilon)
            angle = norm_omega * dt
            try:
                delta_rotation = Rotation.from_rotvec(axis * angle)
            except ValueError:
                delta_rotation = Rotation.identity()
        else:
            delta_rotation = Rotation.identity()

        
        current_orientation = current_orientation * delta_rotation
        orientations.append(current_orientation)

    
    try:
        euler_angles = np.array(
            [r.as_euler("xyz", degrees=False) for r in orientations]
        )
    except ValueError:
        
        euler_angles = np.zeros((len(orientations), 3))

    
    euler_angles = euler_angles[:-1].T
    if isTensor:
        euler_angles = torch.from_numpy(euler_angles)
    return euler_angles


class F32ToINT8(torch.autograd.Function):
    pass

    def __init__(self):
        super(F32ToINT8, self).__init__()

    @staticmethod
    def forward(self, x):
        x[:, :3] = x[:, :3] / 0.000061 / 9.8
        x[:, 3:] = x[:, 3:] / 0.0076 / (torch.pi / 180)

        x = x.to(torch.int32)
        byte0 = x % 256
        byte1 = (x // 256) % 256
        byte2 = (x // 65536) % 256
        byte3 = (x // 16777216) % 256

        x_int8 = torch.stack((byte0, byte1, byte2, byte3), dim=-1).to(torch.uint8)
        return x_int8.float()

    @staticmethod
    def backward(ctx, grad_output):
        
        
        
        scales = torch.tensor(
            [2**24, 2**16, 2**8, 1], device=grad_output.device, dtype=grad_output.dtype
        )
        
        return grad_output.unsqueeze(-1) * scales


class INT8ToF32(nn.Module):
    pass

    def __init__(self):
        super(INT8ToF32, self).__init__()

    def forward(self, x):
        
        
        
        
        byte0 = x[..., 0].to(torch.int32) * 1
        byte1 = x[..., 1].to(torch.int32) * 256
        byte2 = x[..., 2].to(torch.int32) * 65536
        byte3 = x[..., 3].to(torch.int32) * 16777216

        x_float = byte0 + byte1 + byte2 + byte3
        x_float = x_float.float()
        x_float[:, :3] = x_float[:, :3] * 0.000061 * 9.8
        x_float[:, 3:] = x_float[:, 3:] * 0.0076 * (torch.pi / 180)
        return x_float
