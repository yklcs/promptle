import shutil

import T2IBenchmark
import T2IBenchmark.datasets

prompts = T2IBenchmark.datasets.get_coco_30k_captions()
prompts = list(prompts.items())

for id, prompt in prompts[:10000]:
    shutil.copy(
        f"data/val2014/COCO_val2014_{id:012d}.jpg",
        f"data/val2014-10k/COCO_val2014_{id:012d}.jpg",
    )
