"""Split the 30-layer generator in half and decode on the second GPU."""

import torch
from torch import nn


def route_inputs(device):
    def hook(module, args, kwargs):
        torch.cuda.set_device(device)

        def move(value):
            return value.to(device) if torch.is_tensor(value) and value.is_cuda else value

        return tuple(move(x) for x in args), {key: move(x) for key, x in kwargs.items()}

    return hook


def reset_device(module, args, kwargs, output):
    torch.cuda.set_device(0)
    return output


class TextEncoderOnSecondGPU(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.to("cuda:1")

    def forward(self, **kwargs):
        with torch.cuda.device(1):
            embeddings = self.encoder(**kwargs)
        return {name: value.to("cuda:0") for name, value in embeddings.items()}


class DecoderOnSecondGPU(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae.to("cuda:1")

    def decode_to_pixel(self, latents, **kwargs):
        with torch.cuda.device(1):
            return self.vae.decode_to_pixel(latents.to("cuda:1"), **kwargs)


def install(pipe):
    pipe.generator.to("cuda:0")
    blocks = pipe.generator.model.blocks
    for index, block in enumerate(blocks):
        device = torch.device("cuda", 2 * index // len(blocks))
        block.to(device)
        block.register_forward_pre_hook(route_inputs(device), with_kwargs=True)
        block.register_forward_hook(reset_device, with_kwargs=True, always_call=True)
    pipe.generator.model.head.register_forward_pre_hook(
        route_inputs(torch.device("cuda", 0)), with_kwargs=True
    )
    pipe.text_encoder = TextEncoderOnSecondGPU(pipe.text_encoder)
    pipe.vae = DecoderOnSecondGPU(pipe.vae)
    torch.cuda.set_device(0)
    for index in (0, 1):
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
