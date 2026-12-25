"""PyTorch CPU/CUDA tracing, exclusively for diagnostic runs."""

from contextlib import ExitStack, contextmanager
from time import sleep

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from src.models.gui_owl import projections


@contextmanager
def annotate_model(model):
    """Tag launches in their CPU context. GPU kernels execute asynchronously."""
    with ExitStack() as hooks:
        def mark(module, label):
            ranges = []

            def before(*args):
                region = record_function("owl." + (label() if callable(label) else label))
                region.__enter__()
                ranges.append(region)

            def after(*args):
                ranges.pop().__exit__(None, None, None)

            hooks.enter_context(module.register_forward_pre_hook(before))
            hooks.enter_context(module.register_forward_hook(after, always_call=True))

        mark(model.model.visual, "vision")
        mark(model.lm_head, "lm_head")
        for group, layer in projections(model):
            mark(layer, group)
        first = True

        def stage():
            nonlocal first
            name = "first_forward" if first else "decode"
            first = False
            return name

        mark(model, stage)
        yield


def profile_request(timer, image, instruction, budget, path):
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("CUDA profiling unavailable")
    path.parent.mkdir(parents=True, exist_ok=True)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=0, warmup=1, active=1, repeat=1),
        record_shapes=True,
        on_trace_ready=lambda p: p.export_chrome_trace(str(path)),
    ) as prof:
        for _ in range(2):
            with annotate_model(timer.model), record_function("owl.request"):
                result = timer.measure(image, instruction, budget)
            prof.step()
    # Repeat without CPU operator tracing or module hooks. Transfer labels
    # only after checking the complete sequence of CUDA launches in Perfetto.
    cuda_path = path.with_name(path.name.replace(".json.gz", ".cuda.json.gz"))
    lean = profile_cuda(timer, image, instruction, budget, cuda_path)
    if lean["response"] != result["response"]:
        raise RuntimeError("The CPU+CUDA and CUDA-only traces generated different responses")
    return {**result, "trace": path.name, "cuda_trace": cuda_path.name,
            "cuda_trace_action_ms": lean["action_ms"]}


def profile_cuda(timer, image, instruction, budget, path):
    """CUDA launch APIs and GPU events without CPU operator or module hooks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with profile(activities=[ProfilerActivity.CUDA]) as cuda:
        result = timer.measure(image, instruction, budget)
        torch.cuda.synchronize()
        sleep(0.2)  # Drain late CUDA activities outside the timed request.
    cuda.export_chrome_trace(str(path))
    return {**result, "cuda_trace": path.name}
