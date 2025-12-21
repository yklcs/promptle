from pathlib import Path

import ImageReward as ir
import torch
from tqdm import tqdm

if __name__ == "__main__":
    dirs = [
        "images/gen-4step",
        "images/gen-5step",
        "images/gen-6step",
        "images/gen-7step",
        "images/gen-8step",
    ]
    dirs = [Path(dir) for dir in dirs]

    prompts = {
        int(f.stem): f.read_text().strip() for f in Path("prompts").glob("*.txt")
    }
    prompts = dict(list(prompts.items())[:500])

    model = ir.load("ImageReward-v1.0")

    # wins = {dir: 0 for dir in dirs}
    scores = {dir: 0 for dir in dirs}

    with torch.no_grad():
        for id, prompt in tqdm(prompts.items()):
            imgs = [str(Path(dir) / f"{id:06d}.png") for dir in dirs]

            # ranking, rewards = model.inference_rank(prompt, imgs)
            for i in range(len(imgs)):
                score = model.score(prompt, imgs[i])
                scores[dirs[i]] += score

    for k, v in scores.items():
        print(str(k), v / len(prompts))
