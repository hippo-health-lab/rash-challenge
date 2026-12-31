"""Complexity (phase 2): inference FLOPs on one standard input. Lower is better.

The organizers run every model on the same images and prompt until its answer is complete,
and PyTorch's own counter adds up the operations. One multiplication plus one addition = 2 FLOPs.

    from rash_eval.complexity import count_flops, count_parameters
    flops = count_flops(lambda: model.generate(**standard_input, max_new_tokens=2048))

Because the whole answer is generated inside the call, image encoding, the prompt and every
generated token (including reasoning) are counted. If a team uses several models, run all of
them inside the call.

What the counter sees: matrix multiplications, convolutions and PyTorch's built-in attention.
What it does not see: custom GPU code, such as vLLM, the flash-attn package or some quantized
layers. Load the model in plain PyTorch for this measurement, not quantized.
check_flops() compares the result with a rough estimate, to catch operations that were missed.
"""

MAX_PARAMETERS = 30_000_000_000


def count_flops(run):
    """run: a function without arguments that answers the standard input once."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        run()
    return int(counter.get_total_flops())


def count_parameters(*models):
    """Parameters of all models together, for the 30 billion limit. Shared weights count once."""
    seen = {id(p): p.numel() for m in models for p in m.parameters()}
    return sum(seen.values())


def estimate_flops(parameters_used, tokens):
    """Usual approximation for a transformer: 2 x parameters x tokens (input + generated)."""
    return 2 * parameters_used * tokens


def check_flops(measured, parameters_used, tokens, factor=2.0):
    """False if the measurement is more than `factor` times away from the estimate."""
    estimate = estimate_flops(parameters_used, tokens)
    return estimate / factor <= measured <= estimate * factor
