import time

from stable_diffusion_cpp import StableDiffusion

stable_diffusion = StableDiffusion(
    diffusion_model_path="../weights/z_image_turbo-Q4_K_M.gguf",
    llm_path="../weights/Qwen3-4B-Q4_K_M.gguf",
    vae_path="../weights/vae.safetensors",
    offload_params_to_cpu=False,
    diffusion_flash_attn=True,
)

while 1:
    try:
        prompt = input()

        start = time.perf_counter()
        output = stable_diffusion.generate_image(
            prompt=prompt,
            height=3 * 16 * 9,
            width=3 * 16 * 16,
            cfg_scale=1.0,
            sample_steps=6,
        )
        elapsed = time.perf_counter() - start
        print(f"Generation time: {elapsed:.2f}s")
        output[0].convert("RGB").save("output.jpg")
    except KeyboardInterrupt:
        exit(0)
