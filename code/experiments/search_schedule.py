"""Learning-rate schedule, Gumbel scale, and token budget for DLS."""
import math

PROTOCOL = {"target_selection_tokens": 20_000_000, "steps": 250}


def sample_counts():
    samples = math.ceil(PROTOCOL['target_selection_tokens'] / (21 * 1560))
    base, remainder = divmod(samples, PROTOCOL['steps'])
    return [base + int(i < remainder) for i in range(PROTOCOL['steps'])]


def learning_rate(step):
    if not 0 <= step < PROTOCOL['steps']:
        raise ValueError('Step out of range')
    if step < 50:
        return .02 * (step + 1) / 50
    if step >= 200:
        return .02 + (.002 - .02) * (step - 199) / 50
    return .02


def noise_scale(step):
    if not 0 <= step < PROTOCOL['steps']:
        raise ValueError('Step out of range')
    return 1. if step < 200 else 1. + (.1 - 1.) * (step - 199) / 50
