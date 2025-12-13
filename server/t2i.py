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
    generator.manual_seed(42)

    pipe = ZImagePipeline.from_pretrained(
        "Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32",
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


def generate(prompt: str, shape: tuple[int, int], steps: int) -> Image:
    assert pipe is not None

    print(prompt)
    image = pipe(
        prompt=[prompt],
        height=shape[0],
        width=shape[1],
        num_inference_steps=steps,
        guidance_scale=0,
        generator=generator,
    ).images[0]  # type: ignore

    return image
