import t2i
from sentence_transformers import SentenceTransformer

PROMPTS = [
    "happy penguin skating on ice",
    "steaming hot cup of coffee",
]


class ProblemGenerator:
    sent2vec: SentenceTransformer

    def __init__(self):
        self.sent2vec = SentenceTransformer(
            "Xenova/all-MiniLM-L6-v2",
            backend="onnx",
            device="cpu",
            model_kwargs={"file_name": "onnx/model_quantized.onnx"},
        )
        t2i.initialize()

    def __call__(self, prompt: str):
        prompt = prompt.lower().strip()

        img, elapsed = t2i.generate(prompt, (320, 640), 7)
        sentence_embedding = self.sent2vec.encode(
            prompt,
            normalize_embeddings=True,
        ).tolist()

        word_embeddings = [
            self.sent2vec.encode(
                word.lower().strip(),
                normalize_embeddings=True,
            ).tolist()
            for word in prompt.split()
        ]

        return img, elapsed, sentence_embedding, word_embeddings
