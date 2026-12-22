import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..ronin.source.data_glob_speed import GlobSpeedSequence
from ..ronin.source.data_ridi import RIDIGlobSpeedSequence
from ..ronin.source.data_utils import load_cached_sequences
from .constants import DATASET_DICT
from .encoding import get_all_encodings

_LISTS = Path(__file__).resolve().parents[1] / "ronin" / "lists"

_RONIN_LIST = {
    "train": "list_train.txt",
    "val": "list_val.txt",
    "test": "list_test_seen.txt",
    "test_unseen": "list_test_unseen.txt",
}

_RIDI_LIST = {
    "train": "train_list.txt",
    "val": "val_list.txt",
    "test": "test_list.txt",
}


def _quat_mul(q1, q2):
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dim=-1,
    )


def _angular_velocity(orientation, sampling_rate):
    q = torch.as_tensor(np.asarray(orientation, dtype=np.float32))
    if q.shape[0] == 0:
        return torch.zeros((0, 3), dtype=torch.float32)
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-8)
    count = q.shape[0]
    if count < 3:
        return torch.zeros((count, 3), dtype=torch.float32)
    dt = 1.0 / float(sampling_rate)
    dq = torch.zeros_like(q)
    dq[1:-1] = (q[2:] - q[:-2]) / (2.0 * dt)
    dq[0] = (q[1] - q[0]) / dt
    dq[-1] = (q[-1] - q[-2]) / dt
    q_conj = q.clone()
    q_conj[:, :3] *= -1
    omega = 2.0 * _quat_mul(dq, q_conj)
    return omega[:, :3]


def _velocity(position, sampling_rate):
    loc = torch.as_tensor(np.asarray(position, dtype=np.float32))
    loc = loc - loc[:1]
    vel = torch.zeros_like(loc)
    if loc.shape[0] > 1:
        vel[1:] = (loc[1:] - loc[:-1]) * float(sampling_rate)
    return vel


def _native_rate(ts):
    if len(ts) > 1:
        dt = np.diff(ts)
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt):
            return float(1.0 / np.median(dt))
    return 100.0


def _sequence_tensors(feature, aux, sampling_rate):
    ts = aux[:, 0]
    native = _native_rate(ts)
    jump = max(1, int(round(native / sampling_rate)))
    feature = feature[::jump]
    aux = aux[::jump]
    gyro = feature[:, 0:3]
    acc = feature[:, 3:6]
    observation = np.concatenate([acc, gyro], axis=1).astype(np.float32)
    orientation = aux[:, 1:5]
    position = aux[:, 5:8]
    velocity = _velocity(position, sampling_rate).numpy()
    angular = _angular_velocity(orientation, sampling_rate).numpy()
    label = np.concatenate([velocity, angular], axis=1).astype(np.float32)
    return torch.from_numpy(observation), torch.from_numpy(label)


def _ronin_attrs(data_dir, name):
    device = "unknown"
    info_path = Path(data_dir) / name / "info.json"
    try:
        with open(info_path) as handle:
            device = str(json.load(handle).get("device", "unknown"))
    except (OSError, ValueError):
        device = "unknown"
    return {
        "person": "unknown",
        "action": "unknown",
        "device": device,
        "mounted": "unknown",
        "environment": "unknown",
        "annotation": "ARCore",
    }


def _ridi_attrs(data_dir, name):
    parts = str(name).split("_")
    person = parts[0] if parts else "unknown"
    mounted = "_".join(parts[1:]) if len(parts) > 1 else "unknown"
    return {
        "person": person,
        "action": "unknown",
        "device": "unknown",
        "mounted": mounted,
        "environment": "unknown",
        "annotation": "Tango",
    }


def _read_list(path):
    with open(path) as handle:
        return [line.strip() for line in handle if line.strip()]


class SequenceWindowDataset(Dataset):
    def __init__(
        self,
        root,
        data_subdir,
        seq_type,
        list_path,
        label,
        split,
        window_size,
        stride,
        sampling_rate,
        transform=None,
        encoding=True,
        name_to_attrs=None,
        cache_tag="dataset",
        max_sequences=None,
        max_windows=None,
    ):
        self.root = Path(root)
        self.data_dir = self.root / data_subdir
        self.seq_type = seq_type
        self.label = int(label)
        self._label = self.label
        self.split = split
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.sampling_rate = float(sampling_rate)
        self.transform = transform
        self.encoding = encoding
        self.name_to_attrs = name_to_attrs

        names = _read_list(list_path)
        if max_sequences is not None:
            names = names[: int(max_sequences)]
        self.files = names

        cache_path = os.path.join("cache", "ronin_minimal", cache_tag)
        grv_only = split in ("test", "test_unseen")

        self.observations = []
        self.labels = []
        self.encodings = []
        self.windows = []

        for name in names:
            try:
                features, _, aux = load_cached_sequences(
                    seq_type,
                    str(self.data_dir),
                    [name],
                    cache_path=cache_path,
                    grv_only=grv_only,
                )
                observation, label = _sequence_tensors(
                    features[0], aux[0], self.sampling_rate
                )
            except Exception as error:
                print(f"skipping {name}: {error}")
                continue
            if observation.shape[0] < self.window_size:
                continue
            sequence_id = len(self.observations)
            self.observations.append(observation)
            self.labels.append(label)
            if self.encoding:
                attrs = name_to_attrs(self.data_dir, name)
                self.encodings.append(get_all_encodings(attrs, split))
            else:
                self.encodings.append(None)
            for start in range(
                0, observation.shape[0] - self.window_size + 1, self.stride
            ):
                self.windows.append((sequence_id, start, self.window_size))
                if max_windows is not None and len(self.windows) >= int(max_windows):
                    break
            if max_windows is not None and len(self.windows) >= int(max_windows):
                break

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        sequence_id, start, length = self.windows[index]
        observation = self.observations[sequence_id][start : start + length]
        label = self.labels[sequence_id][start : start + length]
        x = observation.transpose(0, 1).contiguous()
        y = label.transpose(0, 1).contiguous()
        pad = self.window_size - length
        if pad > 0:
            x = F.pad(x, (0, pad))
            y = F.pad(y, (0, pad))
        if self.transform is not None:
            x, y = self.transform((x, y))
        if self.encoding:
            encodings, masks = self.encodings[sequence_id]
            if encodings.shape[0] > 1:
                p = torch.ones(encodings.shape[0]) * 0.5
                p[:-1] = p[:-1] / p[:-1].numel() * 0.5
                choice = torch.multinomial(p, 1).item()
            else:
                choice = 0
            encoding = encodings[choice].clone()
            attention_mask = masks[choice].clone()
        else:
            encoding = torch.tensor(0)
            attention_mask = torch.tensor(0)
        return {
            "dataX": x,
            "nextX": x,
            "dataY": y,
            "dataL": torch.tensor(length, dtype=torch.int32),
            "encoding": encoding,
            "attention_mask": attention_mask,
            "name": torch.tensor(sequence_id, dtype=torch.long),
            "index": torch.tensor(start // self.stride, dtype=torch.int32),
            "label": torch.tensor(self.label, dtype=torch.int32),
            "datasets": torch.tensor(self.label, dtype=torch.long),
        }


def build_ronin(
    root,
    split,
    window_size,
    stride,
    sampling_rate,
    transform=None,
    encoding=True,
    max_sequences=None,
    max_windows=None,
):
    list_name = _RONIN_LIST[split]
    label = DATASET_DICT["RoNIN_unseen"] if split == "test_unseen" else DATASET_DICT["RoNIN"]
    return SequenceWindowDataset(
        root=root,
        data_subdir="Data",
        seq_type=GlobSpeedSequence,
        list_path=_LISTS / list_name,
        label=label,
        split=split,
        window_size=window_size,
        stride=stride,
        sampling_rate=sampling_rate,
        transform=transform,
        encoding=encoding,
        name_to_attrs=_ronin_attrs,
        cache_tag=f"ronin_{'grv' if split in ('test', 'test_unseen') else 'all'}",
        max_sequences=max_sequences,
        max_windows=max_windows,
    )


def build_ridi(
    root,
    split,
    window_size,
    stride,
    sampling_rate,
    transform=None,
    encoding=True,
    max_sequences=None,
    max_windows=None,
):
    list_name = _RIDI_LIST[split]
    return SequenceWindowDataset(
        root=root,
        data_subdir="datasets/data_publish_v2",
        seq_type=RIDIGlobSpeedSequence,
        list_path=Path(root) / list_name,
        label=DATASET_DICT["RIDI"],
        split=split,
        window_size=window_size,
        stride=stride,
        sampling_rate=sampling_rate,
        transform=transform,
        encoding=encoding,
        name_to_attrs=_ridi_attrs,
        cache_tag="ridi_all",
        max_sequences=max_sequences,
        max_windows=max_windows,
    )
