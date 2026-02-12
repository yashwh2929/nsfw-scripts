import json
import time
from transformers import pipeline
from collections import Counter
from typing import List, Dict, Any
from urllib.request import urlopen
from PIL import Image
import timm
import torch
import os

# -------------------------------------------------
# Configuration
# -------------------------------------------------
MODEL_NAMES = [
    "Falconsai/nsfw_image_detection",
    "Freepik/nsfw_image_detector",
    "AdamCodd/vit-base-nsfw-detector",
]
NSFW_LABELS = {"nsfw", "adult", "porn", "explicit"}
STRICT_THRESHOLD = 0.75

# Directory for output
OUTPUT_DIR = "scraped_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Marqo model (timm)
MARQO_MODEL_NAME = "hf_hub:Marqo/nsfw-image-detection-384"
marqo_model = None
marqo_transforms = None

# -------------------------------------------------
# Utility Functions
# -------------------------------------------------
def load_models(model_names: List[str]) -> Dict[str, Any]:
    """Load HF pipelines once."""
    return {model_id: pipeline("image-classification", model=model_id) for model_id in model_names}

def normalize_label(label: str) -> str:
    label = label.lower()
    if label in NSFW_LABELS:
        return "adult"
    if label in {"safe", "neutral", "sfw"}:
        return "safe"
    return label

def load_marqo_model():
    global marqo_model, marqo_transforms
    if marqo_model:
        return marqo_model, marqo_transforms

    marqo_model = timm.create_model(MARQO_MODEL_NAME, pretrained=True).eval()
    data_config = timm.data.resolve_model_data_config(marqo_model)
    marqo_transforms = timm.data.create_transform(**data_config, is_training=False)
    return marqo_model, marqo_transforms

# -------------------------------------------------
# Image Classification
# -------------------------------------------------
def classify_image(image_url: str, pipelines: Dict[str, Any]) -> Dict:
    """
    Classify a single image using all HF models + Marqo.
    Output format compatible with scraper module.
    """
    model_results = {}
    all_labels_scores = []
    strict_flag = False

    # HF pipelines
    for model_id, pipe in pipelines.items():
        start_time = time.time()
        try:
            output = pipe(image_url)
            elapsed_time = time.time() - start_time

            model_results[model_id] = {
                "predictions": [
                    {"label": normalize_label(item["label"]), "score": item["score"]}
                    for item in output
                ],
                "time_seconds": elapsed_time
            }

            # Strict adult flag
            for item in model_results[model_id]["predictions"]:
                if item["label"] == "adult" and item["score"] > STRICT_THRESHOLD:
                    strict_flag = True

            all_labels_scores.extend(model_results[model_id]["predictions"])

        except Exception as e:
            model_results[model_id] = {"error": str(e), "time_seconds": None}

    # Marqo model
    try:
        model, transforms_fn = load_marqo_model()
        img = Image.open(urlopen(image_url))
        with torch.no_grad():
            logits = model(transforms_fn(img).unsqueeze(0)).softmax(dim=-1).cpu()
        class_names = model.pretrained_cfg["label_names"]
        top_label = class_names[logits[0].argmax()]

        marqo_output = [
            {"label": "adult" if top_label.lower() == "nsfw" else "safe", "score": float(logits[0][0])},  # nsfw
            {"label": "safe", "score": float(logits[0][1])},  # sfw
        ]

        model_results["Marqo"] = {
            "predictions": marqo_output,
            "time_seconds": None
        }

        if marqo_output[0]["label"] == "adult" and marqo_output[0]["score"] > STRICT_THRESHOLD:
            strict_flag = True

        all_labels_scores.extend(marqo_output)

    except Exception as e:
        model_results["Marqo"] = {"error": str(e), "time_seconds": None}

    return {
        "models": model_results,
        "all_labels_scores": all_labels_scores,
        "strict_adult_flag": strict_flag
    }

# -------------------------------------------------
# Website Classification
# -------------------------------------------------
def classify_website(site_data: Dict, output_file: str = None) -> Dict:
    """
    Classify a website object based on its images.
    Writes line-by-line to JSONL if output_file is provided.
    """
    pipelines = load_models(MODEL_NAMES)
    url = site_data.get("url")
    images = site_data.get("images", [])

    result = {"url": url, "images": {}, "final_url_label": None}

    if not images:
        result["final_url_label"] = "no_images"
        if output_file:
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    image_labels = []
    force_adult = False

    for image_url in images:
        image_result = classify_image(image_url, pipelines)
        result["images"][image_url] = {"models": image_result["models"]}

        if image_result["all_labels_scores"]:
            top_image_label = max(image_result["all_labels_scores"], key=lambda x: x["score"])["label"]
        else:
            top_image_label = None

        result["images"][image_url]["final_image_label"] = top_image_label
        image_labels.append(top_image_label)

        if image_result["strict_adult_flag"]:
            force_adult = True

    if force_adult:
        result["final_url_label"] = "adult"
    else:
        counts = Counter(image_labels)
        result["final_url_label"] = counts.most_common(1)[0][0]

    if output_file:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    return result
