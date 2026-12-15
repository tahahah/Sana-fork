"""Run from the repo root: HF_HUB_OFFLINE=1 PYTHON_DOTENV_DISABLED=1 DPM_TQDM=True python -m scripts.export_web"""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

from app.webui_pacman import (
    ACTION_TO_IDX,
    FlowEuler,
    build_inference_model,
    load_checkpoint_into_model,
    load_config,
)

WEB = Path("datasets/web")
TEST = Path("datasets/web-test")
CFG = 4.5


def temporal_conv(conv: nn.Conv3d) -> nn.Conv2d:
    """Fold the three frames into channels, with one kernel block per frame pair."""
    channels = conv.in_channels
    outputs = conv.out_channels
    layer = nn.Conv2d(
        3 * channels, 3 * outputs, conv.kernel_size[1:], padding=conv.padding[1:]
    )
    blocks = layer.weight.zero_().view(3, outputs, 3, channels, *conv.kernel_size[1:])
    for dst in range(3):
        for src in range(3):
            offset = src - dst + conv.padding[0]
            if 0 <= offset < conv.kernel_size[0]:
                blocks[dst, :, src] = conv.weight[:, :, offset]
    layer.bias.copy_(conv.bias.repeat(3))
    return layer


class FastLiteLA(nn.Module):
    """Linear attention without unbind/pad/33-dim matmul overhead."""

    def __init__(self, attn):
        super().__init__()
        assert isinstance(attn.q_norm, nn.Identity) and isinstance(attn.k_norm, nn.Identity)
        self.qkv = attn.qkv
        self.proj = attn.proj
        self.heads = attn.heads
        self.dim = attn.dim
        self.eps = attn.eps

    def forward(self, x, batch: int):
        q, k, v = (
            self.qkv(x)
            .reshape(batch, 1024, 3, self.heads, self.dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = F.relu(q)
        k = F.relu(k)
        kv = torch.matmul(k.transpose(-1, -2), v)
        k_sum = k.sum(dim=-2).unsqueeze(-1)
        num = torch.matmul(q, kv)
        den = torch.matmul(q, k_sum)
        if num.dtype == torch.float16:
            out = (num.float() / (den.float() + self.eps)).half()
        else:
            out = num / (den + self.eps)
        return self.proj(out.transpose(1, 2).reshape(batch, 1024, self.heads * self.dim))


class FastGLUMBConv(nn.Module):
    """Fixed 32x32 GLUMBConv with 1x1 convs folded into Linear layers."""

    def __init__(self, mlp):
        super().__init__()
        inv = mlp.inverted_conv.conv
        self.inv_lin = nn.Linear(inv.in_channels, inv.out_channels, bias=inv.bias is not None)
        self.inv_lin.weight.data.copy_(inv.weight.data.squeeze(-1).squeeze(-1))
        if inv.bias is not None:
            self.inv_lin.bias.data.copy_(inv.bias.data)
        self.inv_act = mlp.inverted_conv.act
        self.depth_conv = mlp.depth_conv.conv
        self.glu_act = mlp.glu_act
        pt = mlp.point_conv.conv
        self.point_lin = nn.Linear(pt.in_channels, pt.out_channels, bias=pt.bias is not None)
        self.point_lin.weight.data.copy_(pt.weight.data.squeeze(-1).squeeze(-1))
        if pt.bias is not None:
            self.point_lin.bias.data.copy_(pt.bias.data)

    def forward(self, x, batch: int):
        x = self.inv_lin(x)
        if self.inv_act is not None:
            x = self.inv_act(x)
        channels = x.shape[-1]
        x = x.reshape(batch, 32, 32, channels).permute(0, 3, 1, 2)
        x = self.depth_conv(x)
        x = x.permute(0, 2, 3, 1).reshape(batch, 1024, channels)
        x, gate = x.chunk(2, dim=-1)
        return self.point_lin(x * self.glu_act(gate))


class Step(nn.Module):
    @torch.no_grad()
    def __init__(self, model, scheduler):
        super().__init__()
        encoder = model.history_encoder
        first, bn1, relu1, second, bn2, relu2 = encoder.conv3d
        self.history = nn.Sequential(
            temporal_conv(fuse_conv_bn_eval(first, bn1)),
            relu1,
            temporal_conv(fuse_conv_bn_eval(second, bn2)),
            relu2,
        )
        self.skip = temporal_conv(encoder.skip_conv)
        self.project = encoder.conv2d
        self.residual = model.obs_residual

        sana = model.sana
        assert sana.pos_embed_ms is not None  # Populated by the reference pass.
        self.embed = sana.x_embedder
        self.attns = nn.ModuleList([FastLiteLA(block.attn) for block in sana.blocks])
        self.mlps = nn.ModuleList([FastGLUMBConv(block.mlp) for block in sana.blocks])
        self.norm_eps = [block.norm1.eps for block in sana.blocks]
        self.final_linear = sana.final_layer.linear
        self.final_eps = sana.final_layer.norm_final.eps

        time = sana.t_embedder(scheduler.timesteps)
        modulation = sana.t_block(time).reshape(2, 6, 128)
        self.register_buffer("position", sana.pos_embed_ms)
        self.register_buffer("dt", scheduler.sigmas.diff())

        # Precompute per-timestep, per-block LayerNorm and gate constants so FP16 avoids runtime Adds.
        shifts, scales, gates, shifts_ff, scales_ff, gates_ff = [], [], [], [], [], []
        final_shifts, final_scales = [], []
        for i in range(2):
            s1, sc1, g1, s2, sc2, g2 = [], [], [], [], [], []
            for block in sana.blocks:
                sh, sc, ga, shf, scf, gaf = (block.scale_shift_table + modulation[i]).unbind(0)
                s1.append(sh.squeeze(0))
                sc1.append((1 + sc).squeeze(0))
                g1.append(ga.squeeze(0))
                s2.append(shf.squeeze(0))
                sc2.append((1 + scf).squeeze(0))
                g2.append(gaf.squeeze(0))
            shifts.append(torch.stack(s1))
            scales.append(torch.stack(sc1))
            gates.append(torch.stack(g1))
            shifts_ff.append(torch.stack(s2))
            scales_ff.append(torch.stack(sc2))
            gates_ff.append(torch.stack(g2))
            fsh, fsc = (sana.final_layer.scale_shift_table + time[i]).unbind(0)
            final_shifts.append(fsh)
            final_scales.append(1 + fsc)
        self.register_buffer("shifts", torch.stack(shifts))
        self.register_buffer("scales", torch.stack(scales))
        self.register_buffer("gates", torch.stack(gates))
        self.register_buffer("shifts_ff", torch.stack(shifts_ff))
        self.register_buffer("scales_ff", torch.stack(scales_ff))
        self.register_buffer("gates_ff", torch.stack(gates_ff))
        self.register_buffer("final_shifts", torch.stack(final_shifts))
        self.register_buffer("final_scales", torch.stack(final_scales))

        # The three tokens are identical, so every query gets the same value.
        # Project null and all five actions once, packing all blocks side by side.
        actions = torch.cat([torch.zeros(1, 5), torch.eye(5)])
        tokens = sana.attention_y_norm(sana.y_embedder(actions, train=False))
        projections = []
        for block in sana.blocks:
            attention = block.cross_attn
            _, value = attention.kv_linear(tokens).chunk(2, dim=-1)
            projections.append(attention.proj(value))
        table = torch.cat(projections, dim=-1)
        self.register_buffer("null_bias", table[:1])
        self.register_buffer("action_bias", table[1:])

    def forward(self, history, action, noise):
        dtype = self.position.dtype
        h = history.to(dtype)
        a = action.to(dtype)
        latent = noise.to(dtype)
        obs = self.project(self.history(h) + self.skip(h))
        residual = self.residual(obs)
        packed = torch.cat([self.null_bias, a @ self.action_bias]).unsqueeze(1)
        # A 12-way Split exceeds Metal's WebGPU storage-buffer binding limit.
        biases = tuple(packed[..., i * 128 : (i + 1) * 128] for i in range(12))
        for i in range(2):
            # CFG branches are identical until the first action bias broadcasts.
            x = self.embed(torch.cat([latent, obs], dim=1)) + self.position
            for j in range(12):
                norm = F.layer_norm(x, (128,), self.scales[i, j], self.shifts[i, j], self.norm_eps[j])
                x = x + self.gates[i, j] * self.attns[j](norm, 1 if j == 0 else 2) + biases[j]
                norm = F.layer_norm(x, (128,), self.scales_ff[i, j], self.shifts_ff[i, j], self.norm_eps[j])
                x = x + self.gates_ff[i, j] * self.mlps[j](norm, 2)
            x = F.layer_norm(x, (128,), self.final_scales[i], self.final_shifts[i], self.final_eps)
            velocity = self.final_linear(x).transpose(1, 2).reshape(2, 4, 32, 32)
            null, guided = (velocity + residual).chunk(2)
            latent = latent + self.dt[i] * (null + CFG * (guided - null))
        return latent.float()


class Decoder(nn.Module):
    def __init__(self, vae_decoder):
        super().__init__()
        self.net = nn.Sequential(vae_decoder, nn.Hardtanh(0, 1))

    def forward(self, latent):
        dtype = next(self.net.parameters()).dtype
        return self.net(latent.to(dtype)).float()


def export(name, module, inputs, output, verify_cpu=True):
    path = WEB / f"{name}.onnx"
    torch.onnx.export(
        module.eval(),
        tuple(inputs.values()),
        path,
        input_names=list(inputs),
        output_names=[output],
        opset_version=18,
        dynamo=False,
        external_data=False,
    )
    assert path.stat().st_size < 25 * 1024**2
    graph = onnx.load(path).graph
    assert all(len(node.output) <= 6 for node in graph.node)
    assert [item.name for item in graph.input] == list(inputs)
    assert [item.name for item in graph.output] == [output]
    if not verify_cpu:
        return None
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_inputs()] == list(inputs)
    assert [item.name for item in session.get_outputs()] == [output]
    return session


def check(name, actual, reference, atol=1e-4):
    error = np.abs(actual - reference.numpy())
    print(f"{name}: max error {error.max():.6g}, mean error {error.mean():.6g}")
    np.testing.assert_allclose(
        actual, reference.numpy(), atol=atol, rtol=0, equal_nan=False
    )


@torch.no_grad()
def main():
    WEB.mkdir(exist_ok=True)
    TEST.mkdir(exist_ok=True)
    seed = torch.load("datasets/pacman_seed.pt", map_location="cpu", weights_only=False)
    assert seed["latents"].shape == (6, 4, 32, 32) and seed["episodes"][:3] == [0, 0, 0]
    history = seed["latents"][:3].float().reshape(1, 12, 32, 32)
    history.numpy().astype("<f4").tofile(WEB / "seed.bin")

    config = load_config("configs/sana_config/512ms/Sana_pacman.yaml")
    config.work_dir = str(TEST)
    config.vae.finetuned_decoder = "datasets/realtime/vae/taesd_finetuned.pth"
    assert Path(config.vae.finetuned_decoder).is_file()
    model, vae = build_inference_model(config, "cpu")
    load_checkpoint_into_model(
        model, "datasets/realtime/diffusion/epoch_11_step_277500.pth", config, "cpu"
    )

    noise = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(1))
    noise.numpy().astype("<f4").tofile(TEST / "noise.bin")
    actions = torch.eye(5).unsqueeze(1)
    obs = model.encode_obs(history)
    references = []
    for action in actions:
        condition = action.view(1, 1, 1, 5).expand(1, 1, 3, 5).contiguous()
        sampler = FlowEuler(
            model, condition, torch.zeros_like(condition), CFG, {"obs_latent": obs}
        )
        latent = sampler.sample(noise, steps=2)
        rgb = vae.decoder(latent).clamp(0, 1)
        references.append((latent, rgb))

    left = ACTION_TO_IDX["LEFT"]
    latent, rgb = references[left]
    latent.numpy().astype("<f4").tofile(TEST / "latent.bin")
    rgb.numpy().astype("<f4").tofile(TEST / "rgb.bin")

    step = Step(model, sampler.scheduler).eval()
    step_session = export(
        "step",
        step,
        {"history": history, "action": actions[left], "noise": noise},
        "latent",
    )
    decoder = Decoder(vae.decoder).eval()
    decoder_session = export("decoder", decoder, {"latent": latent}, "rgb")

    outputs = []
    for name, index in ACTION_TO_IDX.items():
        action = actions[index]
        latent, rgb = references[index]
        check(f"{name} PyTorch", step(history, action, noise).numpy(), latent)
        inputs = {
            "history": history.numpy(),
            "action": action.numpy(),
            "noise": noise.numpy(),
        }
        (actual,) = step_session.run(["latent"], inputs)
        check(f"{name} ONNX latent", actual, latent)
        (pixels,) = decoder_session.run(["rgb"], {"latent": actual})
        check(f"{name} ONNX RGB", pixels, rgb)
        outputs.append(actual)
    assert len(np.unique(np.concatenate(outputs), axis=0)) == 5

    # Export FP16 weights for WebGPU devices with shader-f16 (2x smaller download & GPU RAM, faster).
    fp16_device = "mps" if torch.backends.mps.is_available() else "cpu"
    step_fp16 = step.to(fp16_device).half()
    decoder_fp16 = decoder.to(fp16_device).half()
    h16 = history.to(fp16_device)
    a16 = actions[left].to(fp16_device)
    n16 = noise.to(fp16_device)
    l16 = references[left][0].to(fp16_device)
    lat16 = step_fp16(h16, a16, n16).cpu()
    rgb16 = decoder_fp16(lat16.to(fp16_device)).cpu()
    check("LEFT FP16 latent", lat16.numpy(), references[left][0], atol=0.05)
    assert np.abs(rgb16.numpy() - references[left][1].numpy()).mean() < 0.005
    export(
        "step-fp16",
        step_fp16,
        {"history": h16, "action": a16, "noise": n16},
        "latent",
        verify_cpu=False,
    )
    export("decoder-fp16", decoder_fp16, {"latent": l16}, "rgb", verify_cpu=False)


if __name__ == "__main__":
    main()
