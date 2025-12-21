from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image.arniqa import ARNIQA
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


def calculate_arniqa(
    image_dir: str,
    prompt_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
):
    metric = ARNIQA(regressor_dataset="koniq10k").cuda()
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
            images = images.float() / 255
            score = metric(images.cuda())
            scores.append(score.item())

    mean_score = np.mean(scores)
    print(f"Mean ARNIQA:    {mean_score:.4f}")

    return mean_score


def main():
    dirs = [
        # "images/gen-8step",
        # "images/gen-7step",
        # "images/gen-6step",
        # "images/gen-5step",
        # "images/gen-4step",
        # "images/gen-8step-uint4",
        # "images/gen-2step",
        # "images/gen-3step",
        "images/gen-baseline",
        # "images/gen-8step-noquantmatmul",
        # "images/gen-8step-nativeattn",
    ]

    for dir in dirs:
        print(dir)
        calculate_arniqa(
            image_dir=dir,
            prompt_dir="prompts/",
            batch_size=128,
            num_workers=16,
        )


if __name__ == "__main__":
    main()
