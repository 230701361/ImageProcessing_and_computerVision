import os
import shutil
from icrawler.builtin import BingImageCrawler

DATASET_DIR = 'dataset'
SPECIES = ['Sparrow', 'Peacock', 'Crow', 'Pigeon', 'Parrot']
IMAGES_PER_SPECIES = 40

def download_images():
    if os.path.exists(DATASET_DIR):
        print(f"Removing existing dataset directory: {DATASET_DIR}")
        shutil.rmtree(DATASET_DIR)
    
    os.makedirs(DATASET_DIR)
    
    for bird in SPECIES:
        print(f"\nDownloading {IMAGES_PER_SPECIES} images for: {bird}...")
        bird_dir = os.path.join(DATASET_DIR, bird)
        os.makedirs(bird_dir)
        
        try:
            # We use BingImageCrawler because GoogleImageCrawler is currently blocked by Google's new DOM changes.
            # This ensures we get EXACT real images of birds instead of fallbacks.
            crawler = BingImageCrawler(
                storage={'root_dir': bird_dir},
                downloader_threads=4
            )
            crawler.crawl(keyword=f"{bird} bird natural photo", max_num=IMAGES_PER_SPECIES)
        except Exception as e:
            print(f"Crawler error for {bird}: {e}")
                
        print(f"Finished downloading images for {bird}.")

if __name__ == '__main__':
    download_images()
