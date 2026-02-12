import scrapy
from scrapy.crawler import CrawlerProcess
import pandas as pd

class ImageSpider(scrapy.Spider):
    name = "image_spider"

    urls_df = pd.read_csv("reachable.csv", usecols=['url'], dtype={'domains': str})
    start_urls = (urls_df['url'] + "/").tolist()

    def parse(self, response):
        

        image_urls = response.css("img::attr(src)").getall()

      
        absolute_image_urls = [response.urljoin(url) for url in image_urls]

        yield {
            'url': response.url,
            'images': absolute_image_urls,
            'image_count': len(absolute_image_urls)
        }


if __name__ == "__main__":
    process = CrawlerProcess(settings={
        "FEEDS": {"results_test.json": {"format": "json"}},
        "LOG_LEVEL": "INFO",
    })

    process.crawl(ImageSpider)
    process.start()
