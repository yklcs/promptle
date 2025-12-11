import time

import sdnq
import torch
from diffusers import ZImagePipeline  # type: ignore
from sdnq.loader import apply_sdnq_options_to_model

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
generator = torch.cuda.manual_seed(42)

while 1:
    prompt = input()
    start = time.perf_counter()
    image = pipe(
        prompt=prompt,
        height=3 * 16 * 9,
        width=3 * 16 * 16,
        num_inference_steps=7,
        guidance_scale=0.0,
        generator=generator,
    ).images[0]
    elapsed = time.perf_counter() - start
    print(f"Generation time: {elapsed:.2f}s")
    image.save("output.jpg")
