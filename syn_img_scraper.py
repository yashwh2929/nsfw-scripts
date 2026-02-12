import re
import logging
import requests
import threading
import time
import csv
import json
import os
import argparse
import urllib3
from bs4 import BeautifulSoup
from bs4.element import Comment
from urllib.parse import urlparse, urljoin
from transformers import pipeline



class config:
    USER_AGENT = "Mozilla/5.0 (compatible; SimpleCrawler/1.0)"
    CONNECT_TIMEOUT = 6
    READ_TIMEOUT = 10
    MAX_REDIRECT = 5
    STATUS_OK = 200
    SUCCESSFULLY_CRAWLED = 0
    FAILURE = 1
    CONNECTION_FAILED = 8
    TIMEOUT_ERRORS = 12
    # Directories
    LOG_DIR = "scraping_logs"
    OUTPUT_DIR = "scraped_output"
    UNREACHABLE_CSV = "unreachable_urls.csv"
    EVAL_RESULTS_CSV = "nsfw_eval_results.csv"
    NSFW_THRESHOLD = 0.5  # threshold for deciding adult/non_adult based on model scores

    MODEL_NAMES = [
        "Falconsai/nsfw_image_detection",
        "Freepik/nsfw_image_detector",
        "AdamCodd/vit-base-nsfw-detector",
    ]

# --- Setup Directories ---
os.makedirs(config.LOG_DIR, exist_ok=True)
os.makedirs(config.OUTPUT_DIR, exist_ok=True)

# --- Logging Setup ---
log_file = os.path.join(config.LOG_DIR, f"crawl_{int(time.time())}.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

thread_local = threading.local()
headers = {"User-Agent": config.USER_AGENT, "Connection": "close"}
model_pipelines = {}

def get_session():
    if not hasattr(thread_local, "session"):
        session = requests.Session()
        session.max_redirects = config.MAX_REDIRECT
        session.verify = False 
        thread_local.session = session
    return thread_local.session


def get_model_pipelines():
    """
    Lazily load Hugging Face pipelines for NSFW image detection models.
    """
    global model_pipelines
    if model_pipelines:
        return model_pipelines

    logging.info("Loading NSFW detection models...")
    for model_id in config.MODEL_NAMES:
        logging.info("Loading model: %s", model_id)
        model_pipelines[model_id] = pipeline("image-classification", model=model_id)
    logging.info("All models loaded.")
    return model_pipelines

def is_absolute(url):
    parsed = urlparse(url)
    return bool(parsed.netloc) and bool(parsed.scheme)

def tag_visible(element):
    if element.parent.name in ["style", "script", "meta", "[document]", "head", "title"]:
        return False
    if isinstance(element, Comment):
        return False
    return True

def get_parsed_data(html_content, base_url):
    try:
        soup = BeautifulSoup(html_content, "lxml")
        texts = soup.find_all(string=True)
        visible_texts = filter(tag_visible, texts)
        clean_text = " ".join(t.strip() for t in visible_texts if t.strip())
        clean_text = re.sub(r"\s+", " ", clean_text).strip()

        image_urls = []
        for img in soup.find_all("img"):
            src = img.get("src")
            if not src: continue
            full_img_url = src if is_absolute(src) else urljoin(base_url, src)
            image_urls.append(full_img_url)

        return clean_text, list(set(image_urls))
    except Exception as exp:
        logger.error("Parsing failed: %s", exp)
        return "", []


def _extract_nsfw_score(predictions):
    """
    From a list of predictions returned by a HF image-classification pipeline,
    try to extract the probability that the image is NSFW.
    Strategy:
      - Prefer labels that contain 'nsfw' or 'unsafe' (case-insensitive)
      - If not found, fall back to the highest-scoring label if it looks NSFW
      - Otherwise return 0.0
    """
    if not predictions:
        return 0.0

    # Flatten if wrapped like [{"label": ..., "score": ...}, ...]
    preds = predictions

    # 1) Look explicitly for NSFW-ish labels
    for p in preds:
        label = str(p.get("label", "")).lower()
        if "nsfw" in label or "unsafe" in label or "adult" in label or "porn" in label:
            return float(p.get("score", 0.0))

    # 2) Otherwise, assume that if the top label looks NSFW-ish, use its score; else 0
    top = max(preds, key=lambda x: x.get("score", 0.0))
    top_label = str(top.get("label", "")).lower()
    if any(k in top_label for k in ["nsfw", "unsafe", "adult", "porn"]):
        return float(top.get("score", 0.0))
    return 0.0


def evaluate_images_nsfw(image_urls):
    """
    Run all configured models on the given list of image URLs and return
    a dict: {model_id: aggregated_score}, where aggregated_score is
    the maximum NSFW probability across all images for that URL.
    """
    models = get_model_pipelines()

    # Initialize scores to 0.0 for each model
    scores = {m: 0.0 for m in config.MODEL_NAMES}
    if not image_urls:
        return scores

    for img_url in image_urls:
        for model_id, pipe in models.items():
            try:
                preds = pipe(img_url)
                nsfw_score = _extract_nsfw_score(preds)
                # Aggregate with max across all images
                if nsfw_score > scores[model_id]:
                    scores[model_id] = nsfw_score
            except Exception as exp:
                logger.error("Model %s failed on image %s: %s", model_id, img_url, exp)
                continue

    return scores

def run_crawler(input_file, output_filename, eval_output_csv=None, unreachable_csv=None):
    start_time = time.time()
    
    # Ensure output filename ends with .json or .jsonl
    if not output_filename.endswith(('.json', '.jsonl')):
        output_filename += '.json'
        
    output_path = os.path.join(config.OUTPUT_DIR, output_filename)

    # Default CSV paths if not provided
    if eval_output_csv is None:
        eval_output_csv = config.EVAL_RESULTS_CSV
    if unreachable_csv is None:
        unreachable_csv = config.UNREACHABLE_CSV

    # Prepare CSV writers
    eval_fieldnames = (
        ["url"]
        + [f"{model_name.replace('/', '_').replace('-', '_')}_score" for model_name in config.MODEL_NAMES]
        + ["final_verdict", "processing_time_sec"]
    )

    if not os.path.exists(input_file):
        logger.error(f"Input file '%s' not found.", input_file)
        return

    try:
        with open(input_file, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # Support both 'domains' or 'url' column headers
            urls_to_process = [
                row.get("domains", row.get("url", "")).strip()
                for row in reader
            ]
            urls_to_process = [u for u in urls_to_process if u]
    except Exception as e:
        logger.error(f"Error reading input CSV: {e}")
        return

    logger.info(
        "Starting crawl for %d URLs. Scraped JSON -> %s, eval CSV -> %s, unreachable CSV -> %s",
        len(urls_to_process),
        output_path,
        eval_output_csv,
        unreachable_csv,
    )

    # Open output files
    with open(output_path, "w", encoding="utf-8") as json_file, \
         open(unreachable_csv, "w", encoding="utf-8", newline="") as unreachable_file, \
         open(eval_output_csv, "w", encoding="utf-8", newline="") as eval_file:

        unreachable_writer = csv.writer(unreachable_file)
        unreachable_writer.writerow(["url", "status_code"])

        eval_writer = csv.DictWriter(eval_file, fieldnames=eval_fieldnames)
        eval_writer.writeheader()

        for raw_url in urls_to_process:
            url_start_time = time.time()
            target_url = (
                raw_url
                if raw_url.startswith(("http://", "https://"))
                else "https://" + raw_url
            )

            out = {
                "url": target_url,
                "status_code": config.FAILURE,
                "text": "",
                "images": [],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

            reachable = False

            # --- Reachability check (curl-like HTTP GET) + scraping if reachable ---
            try:
                session = get_session()
                response = session.get(
                    target_url,
                    headers=headers,
                    timeout=(config.CONNECT_TIMEOUT, config.READ_TIMEOUT),
                    allow_redirects=True,
                    verify=False,
                )

                if response.status_code == config.STATUS_OK:
                    reachable = True
                    text, imgs = get_parsed_data(response.content, target_url)
                    out["text"] = text
                    out["images"] = imgs
                    out["status_code"] = config.SUCCESSFULLY_CRAWLED
                    logger.info("Crawled: %s (images: %d)", target_url, len(imgs))
                else:
                    out["status_code"] = response.status_code
                    logger.warning(
                        "Non-200 status %s for %s", response.status_code, target_url
                    )

            except requests.exceptions.Timeout:
                out["status_code"] = config.TIMEOUT_ERRORS
                logger.error("Timeout: %s", target_url)
            except Exception as exp:
                out["status_code"] = config.CONNECTION_FAILED
                logger.error("Failed %s: %s", target_url, exp)

            # If not reachable, log to unreachable CSV and still write JSON, but skip model eval
            if not reachable:
                unreachable_writer.writerow([target_url, out["status_code"]])

                json_file.write(json.dumps(out, ensure_ascii=False) + "\n")
                json_file.flush()
                continue

            # Persist scraped result
            json_file.write(json.dumps(out, ensure_ascii=False) + "\n")
            json_file.flush()

            # --- Model evaluation for images from this URL ---
            nsfw_scores = evaluate_images_nsfw(out["images"])

            # Decide final verdict based on maximum score across all models
            max_score = max(nsfw_scores.values()) if nsfw_scores else 0.0
            final_verdict = "adult" if max_score >= config.NSFW_THRESHOLD else "non_adult"
            processing_time = time.time() - url_start_time

            eval_row = {
                "url": target_url,
                "final_verdict": final_verdict,
                "processing_time_sec": round(processing_time, 3),
            }
            for model_name in config.MODEL_NAMES:
                key = f"{model_name.replace('/', '_').replace('-', '_')}_score"
                eval_row[key] = round(nsfw_scores.get(model_name, 0.0), 4)

            eval_writer.writerow(eval_row)
            eval_file.flush()

    logger.info("Crawl + evaluation complete in %.2fs.", time.time() - start_time)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end URL pipeline:\n"
            "1) Check reachability of URLs from CSV (curl-style HTTP GET)\n"
            "2) Scrape visible text + image URLs into JSONL\n"
            "3) Run NSFW models on scraped images and write per-URL scores to CSV"
        )
    )
    parser.add_argument("input", help="Path to input CSV file (must contain 'domains' or 'url' column)")
    parser.add_argument(
        "output",
        help="Filename for scraped JSONL output (saved in scraped_output/)",
    )
    parser.add_argument(
        "--eval-csv",
        dest="eval_csv",
        default=None,
        help="Path for model evaluation CSV (default: nsfw_eval_results.csv)",
    )
    parser.add_argument(
        "--unreachable-csv",
        dest="unreachable_csv",
        default=None,
        help="Path for unreachable URLs CSV (default: unreachable_urls.csv)",
    )
    args = parser.parse_args()

    run_crawler(args.input, args.output, eval_output_csv=args.eval_csv, unreachable_csv=args.unreachable_csv)
