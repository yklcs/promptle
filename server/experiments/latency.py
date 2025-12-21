import argparse
import json
import json.tool
import time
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
    parser.add_argument("--attention", default="sage")
    parser.add_argument("-n", type=int, default=1000)
    parser.add_argument("output")
    args = parser.parse_args()

    pipe = ZImagePipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    )
    if "SDNQ" in args.model:
        pipe.to("cuda")
        pipe.transformer = apply_sdnq_options_to_model(
            pipe.transformer, use_quantized_matmul=True
        )
        pipe.text_encoder = apply_sdnq_options_to_model(
            pipe.text_encoder, use_quantized_matmul=True
        )
        pipe.transformer.set_attention_backend(args.attention)
    else:
        pipe.enable_model_cpu_offload()

    prompts = T2IBenchmark.datasets.get_coco_30k_captions()
    prompts = list(prompts.items())

    # warmup
    n_warmup = 5
    for idx, prompt in tqdm(prompts[:n_warmup]):
        start = time.perf_counter()
        image = pipe(
            prompt=[prompt],
            height=512,
            width=512,
            num_inference_steps=args.steps + 1,
            guidance_scale=0,
            generator=generator,
        ).images[0]  # type: ignore

    total = 0

    latencies = []
    for idx, prompt in tqdm(prompts[n_warmup : n_warmup + args.n]):
        start = time.perf_counter()
        image = pipe(
            prompt=[prompt],
            height=512,
            width=512,
            num_inference_steps=args.steps + 1,
            guidance_scale=0,
            generator=generator,
        ).images[0]  # type: ignore
        latencies.append(time.perf_counter() - start)

    with open(args.output, "w") as f:
        json.dump(latencies, f)
