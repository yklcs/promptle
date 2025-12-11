import time

import torch
from diffusers import PipelineQuantizationConfig, ZImagePipeline  # type: ignore

model_id = "Tongyi-MAI/Z-Image-Turbo"

pipeline_quant_config = PipelineQuantizationConfig(
    quant_backend="bitsandbytes_4bit",
    quant_kwargs={
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bfloat16",
        "bnb_4bit_use_double_quant": True,
    },
    components_to_quantize=["text_encoder", "transformer"],
)


pipe = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo",
    torch_dtype=torch.bfloat16,
    quantization_config=pipeline_quant_config,
)

pipe.to("cuda")
pipe.transformer.set_attention_backend("sage")
generator = torch.manual_seed(42)

while 1:
    prompt = input()

    start = time.perf_counter()
    image = pipe(
        prompt=prompt,
        height=3 * 16 * 9,
        width=3 * 16 * 16,
        num_inference_steps=6,
        guidance_scale=0.0,
        generator=generator,
    ).images[0]
    elapsed = time.perf_counter() - start
    print(f"Generation time: {elapsed:.2f}s")

    image.save("output.jpg")
