from icrawler.builtin import BingImageCrawler

# Download Organic waste images
organic_crawler = BingImageCrawler(storage={"root_dir": "data/train/organic"})
organic_crawler.crawl(keyword="organic waste", max_num=200)

# Download Recyclable waste images
recyclable_crawler = BingImageCrawler(storage={"root_dir": "data/train/recyclable"})
recyclable_crawler.crawl(keyword="recyclable waste", max_num=200)

print("✅ Images downloaded &  successfully!")