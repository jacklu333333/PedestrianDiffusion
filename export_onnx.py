import os
import sys
import argparse

import torch
import numpy as np
import torch.nn.functional as F
from torch import nn

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("PD_MINIMAL_MAX_SEQ", "8")
os.environ.setdefault("PD_MINIMAL_MAX_WIN", "512")
HOP = 14

def log(*a):
    print(*a, flush=True)

def build_model(ckpt_path):
    import utils.mmodules as MYMODELs
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = dict(ck["hyper_parameters"])
    model = MYMODELs.PedestrianDiffusion(hp)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, hp

def istft_matrices(hp):
    n_fft = int(hp["n_fft"])
    win_len = int(hp["window_size"])
    win = torch.hann_window(n_fft)
    probe = torch.stft(torch.eye(win_len), n_fft=n_fft, hop_length=HOP, win_length=n_fft,
                       window=win, return_complex=True, pad_mode="constant")
    freq, frames = probe.shape[1], probe.shape[2]
    nb = freq * frames
    br = torch.zeros(nb, freq, frames, dtype=torch.complex64)
    bi = torch.zeros(nb, freq, frames, dtype=torch.complex64)
    fr = torch.view_as_real(br).reshape(nb, -1)
    fi = torch.view_as_real(bi).reshape(nb, -1)
    for k in range(nb):
        fr[k, 2 * k] = 1.0
        fi[k, 2 * k + 1] = 1.0
    Ar = torch.istft(br, n_fft=n_fft, hop_length=HOP, win_length=n_fft, window=win, length=win_len)
    Ai = torch.istft(bi, n_fft=n_fft, hop_length=HOP, win_length=n_fft, window=win, length=win_len)
    return Ar.contiguous(), Ai.contiguous()

class Wrapper(nn.Module):
    def __init__(self, model, Ar, Ai):
        super().__init__()
        self.m = model
        self.register_buffer("Ar", Ar)
        self.register_buffer("Ai", Ai)
        self.register_buffer("idx", torch.arange(int(model.config["window_size"])))

    def forward(self, dataX, encoding, timesteps, noise, dataL):
        m = self.m
        batch = dataX.shape[0]
        x = m.sensorProcessor(dataX)
        vae = m.VAE
        h = F.silu(vae.gn_enc(vae.enc_layer(x)))
        mu = vae.fc_mu(h.flatten(1)).unsqueeze(1)
        enc = torch.cat([mu, encoding], dim=1)
        obs = m.toObservation(torch.cat([noise, x], dim=1))
        est = m.deObservation(m.model(sample=obs, timestep=timesteps,
                                       encoder_hidden_states=enc).sample)
        ts = m.finalLabelProcessor(est)
        nb = self.Ar.shape[0]
        flat = ts.reshape(-1, nb * 2)
        traj = (flat[:, 0::2] @ self.Ar + flat[:, 1::2] @ self.Ai).reshape(batch, 6, self.Ar.shape[1])
        valid = (self.idx.unsqueeze(0) < dataL.unsqueeze(1)).to(traj.dtype).unsqueeze(1)
        return traj * valid

def get_batch(hp):
    try:
        from utils.data import odomDataModule
        dm = odomDataModule(hp, data_dir=os.path.join(ROOT, "datasets"))
    except ImportError:
        from utils.mdatasets import odomDataModule
        dm = odomDataModule(hp, data_dir=os.path.join(ROOT, "datasets", str(hp["dataset"])))
    dm.setup("test")
    return next(iter(dm.test_dataloader()))

def official_ref(model, hp, batch, size, noise):
    model._generate_noise = lambda x, y: noise
    model.VAE.reparameterize = lambda mu, logvar: mu
    model.log_dict = lambda *a, **k: None
    sub = {k: (v[:size] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] >= size else v)
           for k, v in batch.items()}
    with torch.no_grad():
        _, res = model.sequential_forward(sub, mode="test")
    return res["dataX"]

def export_onnx(wrapper, dummy, path):
    import onnx
    names = list(dummy.keys())
    torch.onnx.export(wrapper, tuple(dummy.values()), path, dynamo=False,
                      export_params=True, opset_version=18, do_constant_folding=True,
                      input_names=names, output_names=["trajectory"],
                      dynamic_axes={k: {0: "batch"} for k in names + ["trajectory"]})
    model = onnx.load(path)
    onnx.checker.check_model(model)
    inputs = [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
              for i in model.graph.input]
    log(f"  exported {os.path.getsize(path) / 1e6:.1f} MB, {len(model.graph.node)} nodes")
    log(f"  graph inputs: {[n for n, _ in inputs]}")
    return model

def ort_run(path, dummy):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, ort.SessionOptions(), providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    feed = {k: v.numpy() for k, v in dummy.items() if k in names}
    return sess.run(None, feed)[0]

def consolidate_vae(out_path):
    ds = torch.load(os.path.join(ROOT, "weight/VAESpectrum_weight.ckpt/checkpoint/mp_rank_00_model_states.pt"),
                    map_location="cpu", weights_only=False)
    module = ds["module"]
    keys = sorted(k for k in module if k.startswith("VAE."))
    sd = {k: module[k].float().contiguous() for k in keys}
    torch.save({"state_dict": sd}, out_path)
    log(f"  consolidated VAE: {len(keys)} keys, {os.path.getsize(out_path) / 1e6:.1f} MB")
    return sd

def export_one(name, ckpt, out_dir):
    log(f"===== {name} =====")
    model, hp = build_model(os.path.join(ROOT, ckpt))
    Ar, Ai = istft_matrices(hp)
    log(f"  istft matrices: Ar{tuple(Ar.shape)} Ai{tuple(Ai.shape)}")
    wrapper = Wrapper(model, Ar, Ai).eval()
    batch = get_batch(hp)
    size = 2
    generator = torch.Generator().manual_seed(42)
    noise = torch.randn(batch["dataX"][:size].shape, generator=generator)
    dummy = {"dataX": batch["dataX"][:size].float(),
             "encoding": batch["encoding"][:size].float(),
             "timesteps": torch.full((size,), 999, dtype=torch.long),
             "noise": noise,
             "dataL": batch["dataL"][:size]}
    with torch.no_grad():
        ref_wrapper = wrapper(**dummy)
    ref_official = official_ref(model, hp, batch, size, noise)
    log(f"  wrapper vs official sequential_forward: max_abs_diff={(ref_wrapper - ref_official).abs().max().item():.3e}")
    path = os.path.join(out_dir, f"PedestrianDiffusion_{name}.onnx")
    export_onnx(wrapper, dummy, path)
    out = ort_run(path, dummy)
    log(f"  onnxruntime vs official: max_abs_diff={float(np.abs(out - ref_official.numpy()).max()):.3e}")
    return float(np.abs(out - ref_official.numpy()).max())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "release_assets"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for name, ckpt in [("RoNIN", "weight/RoNIN_sole_weight.ckpt"),
                       ("hybrid", "weight/hybrid_weight.ckpt")]:
        results[name] = export_one(name, ckpt, args.out)
    log("===== VAE consolidation =====")
    consolidate_vae(os.path.join(args.out, "VAESpectrum_weight.ckpt"))
    log("===== summary =====")
    for name, diff in results.items():
        log(f"{name}: onnxruntime max_abs_diff={diff:.3e}")
    for f in sorted(os.listdir(args.out)):
        log(f"{f}: {os.path.getsize(os.path.join(args.out, f)) / 1e6:.1f} MB")

if __name__ == "__main__":
    main()