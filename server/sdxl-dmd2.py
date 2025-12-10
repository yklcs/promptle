import time

import torch
from diffusers import LCMScheduler, StableDiffusionXLPipeline  # type: ignore
from huggingface_hub import hf_hub_download

base_model_id = "stabilityai/stable-diffusion-xl-base-1.0"
repo_name = "tianweiy/DMD2"
ckpt_name = "dmd2_sdxl_4step_lora_fp16.safetensors"

pipe = StableDiffusionXLPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    variant="fp16",
)

pipe.load_lora_weights(hf_hub_download(repo_name, ckpt_name))
pipe.fuse_lora(lora_scale=1)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.to("cuda")


while 1:
    prompt = input()
    start = time.perf_counter()
    image = pipe(
        prompt=prompt,
        num_inference_steps=4,
        guidance_scale=0,
        timesteps=[999, 749, 499, 249],
        height=1024,
        width=1024,
    ).images[0]
    elapsed = time.perf_counter() - start
    print(f"Generation time: {elapsed:.2f}s")
    image.save("output.jpg")
