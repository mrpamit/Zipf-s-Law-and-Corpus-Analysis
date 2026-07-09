import nltk

download_dir = "./nltk_data"

nltk.download("brown", download_dir=download_dir)
nltk.download("punkt", download_dir=download_dir)
nltk.download("universal_tagset", download_dir=download_dir)

print("Download completed!")
import nltk
from nltk.corpus import brown

nltk.data.path.append("./nltk_data")

words = brown.words()
print(len(words))

