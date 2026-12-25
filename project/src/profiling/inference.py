"""Measure one screenshot from decoded RGB pixels to a parsed point."""

from contextlib import ExitStack
from time import perf_counter

import torch
from transformers import StoppingCriteria

from src.evaluation.grounding import parse_point
from src.models.gui_owl import prepare


class FirstToken(StoppingCriteria):
    """Observe the first token after greedy selection. Never stop generation."""

    def __init__(self, event):
        self.event = event
        self.ready = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.ready is None:
            self.event.record()
            self.event.synchronize()
            self.ready = perf_counter()
        return False


def finish(response, tokens, eos_ids):
    """Do not score a partial response, even if it already contains coordinates."""
    complete = bool(tokens) and tokens[-1] in eos_ids
    point = parse_point(response) if complete else None
    return dict(response=response, output_tokens=len(tokens), point=point,
                status="ok" if complete else "truncated")


class RequestTimer:
    def __init__(self, model, processor, generation):
        self.model, self.processor, self.generation = model, processor, generation
        eos = generation.eos_token_id
        self.eos_ids = eos if isinstance(eos, list) else [eos]
        self.vision_start, self.vision_end, self.text_start, self.text_end, self.first, self.end = (
            torch.cuda.Event(enable_timing=True) for _ in range(6)
        )

    @torch.inference_mode()
    def measure(self, image, instruction, budget):
        first = FirstToken(self.first)
        vision = self.model.model.visual
        language = self.model.model.language_model
        counts = [0, 0]

        def vision_start(*args):
            counts[0] += 1
            self.vision_start.record()

        def text_start(*args):
            counts[1] += 1
            if counts[1] == 1:
                self.text_start.record()

        def text_end(*args):
            if counts[1] == 1:
                self.text_end.record()

        with ExitStack() as stack:
            stack.enter_context(vision.register_forward_pre_hook(vision_start))
            stack.enter_context(vision.register_forward_hook(lambda *_: self.vision_end.record()))
            stack.enter_context(language.register_forward_pre_hook(text_start))
            stack.enter_context(language.register_forward_hook(text_end))

            torch.cuda.synchronize()
            start = perf_counter()
            inputs, info = prepare(self.model, self.processor, image, instruction, budget)
            torch.cuda.synchronize()
            prepared = perf_counter()
            output = self.model.generate(
                **inputs, generation_config=self.generation, use_model_defaults=False,
                stopping_criteria=[first],
            )
            self.end.record()
            self.end.synchronize()
            generated = perf_counter()
            tokens = output[0, info["prompt_tokens"]:].tolist()
            response = self.processor.decode(tokens, skip_special_tokens=True)
            result = finish(response, tokens, self.eos_ids)
            done = perf_counter()

        if counts != [1, len(tokens)] or first.ready is None:
            raise RuntimeError(f"Unexpected vision/text forward counts {counts} for {len(tokens)} tokens")
        decode_ms = self.first.elapsed_time(self.end)
        return {
            **info, **result,
            "prepare_ms": (prepared - start) * 1000,
            "vision_ms": self.vision_start.elapsed_time(self.vision_end),
            "prefill_ms": self.text_start.elapsed_time(self.text_end),
            "ttft_ms": (first.ready - start) * 1000,
            "decode_ms": decode_ms,
            "decode_tps": (len(tokens) - 1) * 1000 / decode_ms if len(tokens) > 1 else None,
            "parse_ms": (done - generated) * 1000,
            "action_ms": (done - start) * 1000,
        }
