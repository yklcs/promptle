from cleanfid import fid

dirs = [
    # "images/gen-2step",
    # "images/gen-3step",
    # "images/gen-4step",
    # "images/gen-5step",
    # "images/gen-6step",
    # "images/gen-7step",
    # "images/gen-8step",
    # "images/gen-8step-uint4",
    "images/gen-baseline",
    # "images/gen-8step-noquantmatmul",
    # "images/gen-8step-nativeattn",
]

for dir in dirs:
    score = fid.compute_fid(
        dir,
        "data/val2014",
        batch_size=128,
    )
    print(dir, score)
