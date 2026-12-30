"""原版 TherVideo 加载后，stream = AAAA5(pipe)，逐帧调用 stream.predict(rgb)。
输入为 512×640 的 uint8 RGB。每段视频使用独立的 pipeline 和历史。
"""
import numpy as np
import torch
from thervideo.pipeline import flow_sigmas


class AAAA5:
    def __init__(self, pipe):
        self.p = pipe
        self.frames = []
        self.history = None
        self.step = 0
        self.sigmas = flow_sigmas(30, 5.).to(pipe.device)
        pipe.transformer.rope.register_forward_hook(self.position)

    def position(self, rope, args, output):
        # 滑动后锚点编号仍为 0，其余四块保留真实时间编号。空间位置不变。
        if self.step < 5:
            return
        d = rope.head_dim - 2 * (rope.head_dim // 3)
        freq = 1 / rope.theta ** (torch.arange(0, d, 2, device=self.p.device).float() / d)
        time = torch.arange(self.step-3, self.step+1, device=self.p.device)
        phase = (time[:, None] * freq).repeat_interleave(2, -1)
        for tensor, values in zip(output, (phase.cos(), phase.sin())):
            tensor.view(5, -1, rope.head_dim)[1:, :, :d] = values[:, None]

    @torch.no_grad()
    def predict(self, rgb):
        if rgb.shape != (512, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError('Expected 512x640 uint8 RGB')
        if not self.frames:
            self.frames = [rgb.copy()]  # 单张 A 先生成锚点轨迹
            self.generate()
        if len(self.frames) == 5:
            self.frames.pop(1)
            self.history = self.history[:, :, :, [0, 2, 3, 4]]
        self.frames.append(rgb.copy())
        z = self.generate()
        p = self.p
        # 整窗解码，只有末帧作为本次输出。沿用完整版先平均再截断的顺序。
        image = p.vae.decode(z * p.lat_std + p.lat_mean).sample[0, :, -1].mean(0)
        return ((image + 1)*127.5).round().clamp(0, 255).byte().cpu().numpy()

    def generate(self):
        p = self.p
        # 首张独立，后续每张重复四次，原版 VAE 每次重新编码整个窗口。
        frames = [self.frames[0]] + [f for f in self.frames[1:] for _ in range(4)]
        rgb = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)[None].to(p.device)
        mean = p.vae.encode(rgb.float()/127.5-1).latent_dist.mode()
        cond = ((mean - p.lat_mean) / p.lat_std).bfloat16()
        text = p.text_embeds['agc8', 'video'].to(p.device)[None]
        rng = torch.Generator(device=p.device).manual_seed(100 + self.step)
        x = torch.randn(cond.shape, device=p.device, generator=rng)
        # 初始噪声和每步更新后都恢复旧轨迹，末块自由生成。
        if self.history is not None:
            x[:, :, :-1] = self.history[0]
        states = [x]
        for i, sigma in enumerate(self.sigmas):
            t = (sigma * 1000).view(1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                vc = p.transformer(x.bfloat16(), cond, t, text).float()
                vu = p.transformer(x.bfloat16(), torch.zeros_like(cond), t, text).float()
            nxt = self.sigmas[i+1] if i+1 < len(self.sigmas) else 0.
            x = x + (vu + 2*(vc-vu)) * (nxt-sigma)
            if self.history is not None:
                x[:, :, :-1] = self.history[i+1]
            states.append(x)
        self.history = torch.stack(states)
        self.step += 1
        return x
