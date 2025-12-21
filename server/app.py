import hashlib
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from problem import ProblemGenerator

app = Flask(__name__)
CORS(app)  # Enable CORS for development

img_dir = Path("images")
img_dir.mkdir(exist_ok=True)

generator = ProblemGenerator()
generation_lock = threading.Lock()


PROMPTS = [
    "kitten napping on a cloud",
    # "oil painting of neural network",
    # "snowing university campus at night",
    # "full moon in night sky",
    # "white cat sleeping on bed",
]
prompt_id = 0


def get_prompt_hash(prompt: str) -> str:
    return hashlib.md5(prompt.encode()).hexdigest()


@app.route("/problem", methods=["POST"])
def problem():
    global prompt_id

    print("POST /problem")

    prompt = PROMPTS[prompt_id % len(PROMPTS)]
    prompt = prompt.lower().strip()
    prompt_hash = get_prompt_hash(prompt)
    image_path = img_dir / f"{prompt_hash}.jpg"
    prompt_id += 1

    with generation_lock:
        image, elapsed, sentence_embedding, word_embeddings = generator(prompt)
        image.save(image_path, format="JPEG")

    return jsonify(
        {
            "image": f"/image/{prompt_hash}",
            "sentence_embedding": sentence_embedding,
            "word_embeddings": word_embeddings,
            "elapsed": elapsed,
        },
    )


@app.route("/image/", methods=["POST"])
def create_image():
    data = request.get_json()
    prompt: str = data.get("prompt")
    prompt = prompt.lower().strip()

    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    prompt_hash = get_prompt_hash(prompt)
    image_path = img_dir / f"{prompt_hash}.jpg"

    with generation_lock:
        image, elapsed, _, _ = generator(prompt)
        image.save(image_path, format="JPEG")

    return jsonify({"image": f"/image/{prompt_hash}", "elapsed": elapsed})


@app.route("/image/<id>")
def get_image(id):
    image_path = img_dir / f"{id}.jpg"

    if not image_path.exists():
        return jsonify({"error": "Image not found"}), 404

    return send_file(image_path, mimetype="image/jpeg")
