import torch
from diffusers import PipelineQuantizationConfig, ZImagePipeline  # type: ignore

model_id = "Tongyi-MAI/Z-Image-Turbo"
torch_dtype = torch.bfloat16


pipeline_quant_config = PipelineQuantizationConfig(
    quant_backend="bitsandbytes_4bit",
    quant_kwargs={
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bf16",
        "bnb_4bit_use_double_quant": True,
    },
    components_to_quantize=["text_encoder", "transformer"],
)


pipe = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo",
    torch_dtype=torch.bfloat16,
)

pipe.to("cuda")

generator = torch.Generator("cuda").manual_seed(42)
while 1:
    prompt = input()
    image = pipe(
        prompt=prompt,
        height=512,
        width=512,
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=generator,
    ).images[0]
    image.save("output.jpg")
