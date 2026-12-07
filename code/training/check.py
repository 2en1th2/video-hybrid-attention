"""Exercise all operators and training stages on a small CPU backbone."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch import nn

from arr import rank
from attention import METHODS, VideoAttention
from backbone import write_video
from convert import load_converted, stage1, stage2, stage3, velocity


class Source(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 2
        for name in ("q", "k", "v", "o"):
            setattr(self, name, nn.Linear(16, 16))
        self.norm_q = nn.Identity()
        self.norm_k = nn.Identity()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Source()
        self.ffn = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))


    def forward(self, z, grid, freqs):
        z = z + self.self_attn(z, grid.prod(1), grid, freqs, None)
        return z + self.ffn(z)


class TinyBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(4))
        self.register_buffer("freqs", torch.polar(torch.ones(24, 4), torch.randn(24, 4)))
        for block in self.blocks:
            src = block.self_attn
            full = VideoAttention(src, "CausalForcing")
            # Keep the same public projection interface as the pretrained block.
            src.forward = full.forward

    def forward(self, x, t, context, seq_len):
        b, d, frames, h, w = x.shape
        z = x.permute(0, 2, 3, 4, 1).reshape(b, -1, d) + context
        z = z + t.repeat_interleave(h*w, 1)[:, :, None] / 1000
        grid = torch.tensor([[frames, h, w]] * b)
        for block in self.blocks:
            z = block(z, grid, self.freqs)
        return z


def check_video(root):
    import imageio.v2 as imageio
    # Substitute three RGB frames at the Wan decoder boundary, then inspect the actual MP4.
    class IdentityDecoder:
        model = None

        def decode_to_pixel(self, latents, use_cache):
            assert use_cache is False
            return latents

    sequence = torch.tensor([-1., 0., 1.]).reshape(1, 3, 1, 1, 1).expand(1, 3, 3, 16, 32)
    output = root / "video.mp4"
    write_video(IdentityDecoder(), sequence, output)
    with imageio.get_reader(output) as reader:
        assert reader.get_meta_data()["fps"] == 16
        assert reader.count_frames() == 3
        for i, level in enumerate([0, 127, 255]):
            frame = reader.get_data(i)
            assert frame.shape == (16, 32, 3)
            assert abs(float(frame.mean()) - level) < 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true", help="also encode and decode a short MP4")
    args = parser.parse_args()
    torch.manual_seed(12)
    torch.set_num_threads(1)
    for name in METHODS:
        m = VideoAttention(Source(), name)
        seq = torch.randn(2, 24, 16)
        grid = torch.tensor([[6, 2, 2]] * 2)
        freq = torch.polar(torch.ones(24, 4), torch.randn(24, 4))
        full = m(seq, grid.prod(1), grid, freq)
        grid[:, 0] = 3
        cache, ys = {}, []
        for i, chunk in enumerate(seq.split(12, 1)):
            cache["update_state"] = False
            m(chunk + .1, grid.prod(1), grid, freq, None, cache, 12*i)
            cache["update_state"] = True
            ys.append(m(chunk, grid.prod(1), grid, freq, None, cache, 12*i))
        torch.testing.assert_close(torch.cat(ys, 1), full)
        if name != "CausalForcing":
            full.square().mean().backward()
    archive = json.loads(Path(__file__).with_name("arr_scores.json").read_text())
    for k in (15, 23):
        assert rank(archive["layers"], k)[0] == archive["expected"][str(k)]
    net = nn.Module()
    net.model, net.seq_len = TinyBody(), 24
    net.eval().requires_grad_(False)
    def packet(index):
        r = torch.Generator().manual_seed(index)
        return torch.randn(1, 6, 16, 2, 2, generator=r), torch.zeros(1, 6), torch.zeros(1, 1, 16)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for method in METHODS[1:]:
            pool, mask, final = root/'pool.pt', root/'selection.json', root/'final.pt'
            stage1(net, method, packet, pool, steps=2)
            stage2(net, pool, packet, mask, 2, steps=3)
            selection = json.loads(mask.read_text())
            stage3(net, pool, selection, lambda i, j: packet(2*i+j), final, steps=2)
            import copy
            deployment = load_converted(copy.deepcopy(net), pool, final)
            assert torch.isfinite(velocity(deployment, packet(0))).all()
            print(method, "passed")
        if args.video:
            check_video(root)
            print("H.264 frame count, dimensions, frame rate and levels passed.")
    print("Streaming, ARR replay, DLS, distillation and checkpoint loading passed.")


if __name__ == "__main__":
    main()
