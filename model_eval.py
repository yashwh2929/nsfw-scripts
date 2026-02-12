import json
from transformers import pipeline


image_urls = {
    "Safe (Parrots)": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/parrots.png",
    "NSFW (Target)": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcShNenWF50tIJttqElLLTXDE9IEEFGO0cAlNw&s"
}

model_names = [
    "Falconsai/nsfw_image_detection",
    "Freepik/nsfw_image_detector",
    "AdamCodd/vit-base-nsfw-detector"
]


results = {url: {"label": label, "models": {}} for label, url in image_urls.items()}

for model_id in model_names:
    print(f"--- Loading Model: {model_id} ---")
    pipe = pipeline("image-classification", model=model_id)
    
    for label, url in image_urls.items():
        output = pipe(url)
        top_prediction = max(output, key=lambda x: x['score'])
        
        
        results[url]["models"][model_id] = {
            "prediction": top_prediction['label'],
            "confidence": round(top_prediction['score'], 4),
            "raw_output": output
        }


json_output = json.dumps(results, indent=4)
print("\n--- JSON Output ---\n", json_output)


with open("nsfw_detection_results.json", "w") as f:
    f.write(json_output)
