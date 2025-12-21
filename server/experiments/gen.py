import argparse
from pathlib import Path

import T2IBenchmark
import T2IBenchmark.datasets
import torch
from diffusers import ZImagePipeline  # type: ignore
from sdnq.loader import apply_sdnq_options_to_model
from tqdm import tqdm

generator = torch.Generator(device="cuda")
generator.manual_seed(42)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Disty0/Z-Image-Turbo-SDNQ-int8")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--prompts", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--attention", default="sage")
    parser.add_argument("--no-quant-matmul", action="store_false")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    pipe = ZImagePipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    )
    if "SDNQ" in args.model:
        pipe.to("cuda")
        pipe.transformer = apply_sdnq_options_to_model(
            pipe.transformer, use_quantized_matmul=args.no_quant_matmul
        )
        pipe.text_encoder = apply_sdnq_options_to_model(
            pipe.text_encoder, use_quantized_matmul=args.no_quant_matmul
        )
    else:
        pipe.enable_model_cpu_offload()
    pipe.transformer.set_attention_backend(args.attention)

    prompts = T2IBenchmark.datasets.get_coco_30k_captions()
    prompts = list(prompts.items())

    for idx, prompt in tqdm(prompts[args.start : args.prompts]):
        try:
            image = pipe(
                prompt=[prompt],
                height=512,
                width=512,
                num_inference_steps=args.steps + 1,
                guidance_scale=0,
                generator=generator,
            ).images[0]  # type: ignore
            image.save(args.output / f"{idx:06d}.png")
        except RuntimeError as e:
            print(e)
            continue
