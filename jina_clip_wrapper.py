from transformers import AutoModel
from PIL import Image
import base64
import io
import os
import torch


device_name = os.getenv("JINA_CLIP_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
device = torch.device(device_name)

model = AutoModel.from_pretrained(
    "jinaai/jina-clip-v2",
    trust_remote_code=True
).to(device).eval()


def embed_texts(texts):
    """
    texts:
        list[str]

    return:
        list[list[float]]
    """

    embeddings = model.encode_text(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()


def embed_images(images):
    """
    images:
        list[str]

    输入可以是:
        image path
        或 data URI

    return:
        list[list[float]]
    """
    print("JINA embed_images called, count=", len(images))
    pil_images = []

    for img in images:

        if img.startswith("data:image"):

            data = img.split(",")[1]

            image_bytes = base64.b64decode(data)

            image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

        else:

            image = Image.open(img).convert("RGB")


        pil_images.append(image)


    embeddings = model.encode_image(
        pil_images,
        normalize_embeddings=True
    )

    return embeddings.tolist()
