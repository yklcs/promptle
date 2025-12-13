import torch
from diffusers import ZImagePipeline  # type: ignore

pipe = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=False,
)


pipe.enable_model_cpu_offload()
pipe.transformer.set_attention_backend("flash")
pipe.transformer.compile()


while 1:
    prompt = input()

    image = pipe(
        prompt=prompt,
        height=1024,
        width=1024,
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=torch.Generator("cuda").manual_seed(42),
    ).images[0]

    image.save("output.jpg")
