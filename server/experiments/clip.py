from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchmetrics.multimodal import CLIPScore
from tqdm import tqdm


class ImagePromptDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        prompt_dir: Path,
    ):
        self.image_dir = Path(image_dir)
        self.prompt_dir = Path(prompt_dir)

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.image_files = sorted(
            [
                f
                for f in self.image_dir.iterdir()
                if f.suffix.lower() in image_extensions
            ]
        )

        self.pairs = []
        for img_file in self.image_files:
            prompt_file = self.prompt_dir / f"{img_file.stem}.txt"
            if prompt_file.exists():
                self.pairs.append((img_file, prompt_file))
            else:
                print(f"Warning: No prompt found for {img_file.name}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, prompt_path = self.pairs[idx]
        image = torchvision.io.decode_image(img_path)
        with open(prompt_path, "r", encoding="utf-8") as f:
            prompt = f.read().strip()

        return image, prompt


def calculate_clipscore(
    image_dir: str,
    prompt_dir: str,
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 32,
    num_workers: int = 4,
):
    metric = CLIPScore(model_name_or_path=model_name).cuda()
    dataset = ImagePromptDataset(Path(image_dir), Path(prompt_dir))
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    scores = []
    with torch.no_grad():
        for images, prompts in tqdm(dataloader):
            score = metric(images.cuda(), list(prompts))
            scores.append(score.item())

    # Calculate statistics
    mean_score = np.mean(scores)

    print(f"Mean CLIPScore:    {mean_score:.4f}")

    return mean_score


def main():
    # calculate_clipscore(
    #     image_dir="images/gen-4step",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-5step",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-6step",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-7step",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-8step",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-8step-uint4",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-3step",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-2step",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    calculate_clipscore(
        image_dir="images/gen-baseline",
        prompt_dir="prompts/",
        model_name="openai/clip-vit-base-patch32",
        batch_size=128,
        num_workers=16,
    )
    # calculate_clipscore(
    #     image_dir="images/gen-8step-noquantmatmul",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )
    # calculate_clipscore(
    #     image_dir="images/gen-8step-nativeattn",
    #     prompt_dir="prompts/",
    #     model_name="openai/clip-vit-base-patch32",
    #     batch_size=128,
    #     num_workers=16,
    # )


if __name__ == "__main__":
    main()
