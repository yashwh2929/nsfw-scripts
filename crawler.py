import re
import logging
import requests
import threading
import time
import csv
import json
import os
from bs4 import BeautifulSoup
from bs4.element import Comment
from urllib.parse import urlparse, urljoin

# Import our model processing module
import model_evaluation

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
    LOG_DIR = "scraping_logs"
    OUTPUT_DIR = "scraped_output"

os.makedirs(config.LOG_DIR, exist_ok=True)
os.makedirs(config.OUTPUT_DIR, exist_ok=True)

log_file = os.path.join(config.LOG_DIR, f"crawl_{int(time.time())}.log")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger(__name__)

thread_local = threading.local()
headers = {"User-Agent": config.USER_AGENT, "Connection": "close"}

def get_session():
    if not hasattr(thread_local, "session"):
        session = requests.Session()
        session.max_redirects = config.MAX_REDIRECT
        session.verify = False
        thread_local.session = session
    return thread_local.session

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

def run_crawler(input_file, output_filename):
    start_time = time.time()

    if not output_filename.endswith(('.json', '.jsonl')):
        output_filename += '.json'

    scraper_output_path = os.path.join(config.OUTPUT_DIR, output_filename)
    model_output_path = os.path.splitext(scraper_output_path)[0] + "_processed.jsonl"

    if not os.path.exists(input_file):
        logger.error(f"Input file '{input_file}' not found.")
        return

    with open(scraper_output_path, 'w', encoding='utf-8') as scraper_json_file, \
         open(model_output_path, 'w', encoding='utf-8') as model_json_file:

        try:
            with open(input_file, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                urls_to_process = [row.get('domains', row.get('url', '')).strip() for row in reader]
                urls_to_process = [u for u in urls_to_process if u]
        except Exception as e:
            logger.error(f"Error reading input CSV: {e}")
            return

        logger.info(f"Starting crawl for {len(urls_to_process)} URLs.")

        for raw_url in urls_to_process:
            target_url = raw_url if raw_url.startswith(("http://", "https://")) else "https://" + raw_url
            out = {
                "url": target_url,
                "status_code": config.FAILURE,
                "text": "",
                "images": [],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }

            try:
                session = get_session()
                response = session.get(target_url, headers=headers,
                                       timeout=(config.CONNECT_TIMEOUT, config.READ_TIMEOUT),
                                       allow_redirects=True, verify=False)

                if response.status_code == config.STATUS_OK:
                    text, imgs = get_parsed_data(response.content, target_url)
                    out["text"] = text
                    out["images"] = imgs
                    out["status_code"] = config.SUCCESSFULLY_CRAWLED
                    logger.info(f"Crawled: {target_url}")
                else:
                    out["status_code"] = response.status_code
                    logger.warning(f"Status {response.status_code} for {target_url}")

            except requests.exceptions.Timeout:
                out["status_code"] = config.TIMEOUT_ERRORS
                logger.error(f"Timeout: {target_url}")
            except Exception as exp:
                out["status_code"] = config.CONNECTION_FAILED
                logger.error(f"Failed {target_url}: {exp}")

            
            scraper_json_file.write(json.dumps(out, ensure_ascii=False) + "\n")
            scraper_json_file.flush()

            
            if out["images"]:
                site_for_model = {"url": out["url"], "images": out["images"]}
                model_evaluation.classify_website(site_for_model, output_file=model_output_path)

    logger.info(f"Crawl + model processing complete in {time.time() - start_time:.2f}s.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Crawler + NSFW Model Integration")
    parser.add_argument("input", help="Path to input CSV file")
    parser.add_argument("output", help="Filename for output JSONL (saved in scraped_output/)")
    args = parser.parse_args()
    run_crawler(args.input, args.output)
