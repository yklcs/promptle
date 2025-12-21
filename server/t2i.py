import time

import torch
from diffusers import ZImagePipeline  # type: ignore
from PIL.Image import Image
from sdnq.loader import apply_sdnq_options_to_model

generator: torch.Generator | None = None
pipe: ZImagePipeline | None = None


def initialize():
    global generator, pipe

    if pipe is not None:
        return

    generator = torch.Generator(device="cuda")

    pipe = ZImagePipeline.from_pretrained(
        "Disty0/Z-Image-Turbo-SDNQ-int8",
        torch_dtype=torch.bfloat16,
    )
    pipe.to("cuda")
    pipe.transformer = apply_sdnq_options_to_model(
        pipe.transformer, use_quantized_matmul=True
    )
    pipe.text_encoder = apply_sdnq_options_to_model(
        pipe.text_encoder, use_quantized_matmul=True
    )
    pipe.transformer.set_attention_backend("sage")


def generate(prompt: str, shape: tuple[int, int], steps: int) -> tuple[Image, float]:
    assert pipe is not None and generator is not None
    generator.manual_seed(42)

    start = time.perf_counter()
    image = pipe(
        prompt=[prompt],
        height=shape[0],
        width=shape[1],
        num_inference_steps=steps,
        guidance_scale=0,
        generator=generator,
    ).images[0]  # type: ignore
    elapsed = time.perf_counter() - start

    return image, elapsed
