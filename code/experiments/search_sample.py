"""Full21 samples and frozen hidden targets for DLS."""
import torch


def encode_prompts(encoder, prompts):
    with torch.no_grad():
        return [encoder([p])['prompt_embeds'].detach().cpu() for p in prompts]


def prepare_sample(model, context, sample_index, seed=42):
    rng = torch.Generator(device='cpu').manual_seed(seed + sample_index)
    noisy = torch.randn((1, 21, 16, 60, 104), generator=rng, dtype=torch.float32)
    ids = torch.randint(0, len(model.scheduler.timesteps), (7,), generator=rng, dtype=torch.int64)
    timestep = model.scheduler.timesteps[ids].repeat_interleave(3).unsqueeze(0)
    return {'noisy': noisy.to(device='cuda', dtype=torch.bfloat16).permute(0, 2, 1, 3, 4),
            'timestep': timestep.to(device='cuda', dtype=torch.float32),
            'context': context.to('cuda')}


def forward(model, sample):
    return model.model(sample['noisy'], t=sample['timestep'], context=sample['context'], seq_len=model.seq_len)


def teacher_hidden(model, lease, sample):
    references = [None] * 30
    handles = []
    for i, block in enumerate(model.model.blocks):
        def hook(_module, _inputs, output, index=i):
            if output.shape[1] != 32760:
                raise ValueError('Full21 token count changed')
            references[index] = output.detach()
        handles.append(block.register_forward_hook(hook))
    try:
        with lease.teacher(), torch.autocast('cuda', dtype=torch.bfloat16):
            forward(model, sample)
    finally:
        for handle in handles:
            handle.remove()
    if any(x is None for x in references):
        raise RuntimeError('Missing teacher layer outputs')
    return references
