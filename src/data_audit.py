from pathlib import Path
from PIL import Image
import hashlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT/"dataset"/"raw"/"data"

image_hashes = {}
duplicates = []
corrupted_images = []
for folder in DATASET_ROOT.iterdir():
    for file in folder.iterdir():
        if file.is_file():
            try:
               with open(file,"rb") as f:
                   content = f.read()
                   hashvalue = hashlib.sha256(content).hexdigest()
                   image_hashes.setdefault(hashvalue,[]).append(file)
            except Exception as e:
                corrupted_images.append(file)
                
for hashvalues,filenames in image_hashes.items():
    if len(filenames) > 1:
        duplicates.append(filenames)

print("Total images:", sum(len(files) for files in image_hashes.values()))
print("Unique images:", len(image_hashes))
print("Duplicate groups:", len(duplicates))
print("Duplicate files:", sum(len(files) for files in duplicates))
print("Duplicates:", duplicates)
























# class_folder = next(DATASET_ROOT.iterdir())
# img_path = next(class_folder.iterdir())
# img = Image.open(img_path)
# print(f"Image : {img_path.name}")
# print(f"Image Dimensions: {img.size}")
# print(f"Image Colors : {img.mode}")
# print(f"Image : {img.format}")


# images = set()
# resolutions = {}
# formats = {}
# colors = {}
# corrupted_images = []
# for folder in DATASET_ROOT.iterdir():
#     for file in folder.iterdir():
#         if file.is_file():
#             try:
#                 with Image.open(file) as img:
#                     dimensions = img.size
#                     resolutions[dimensions] = resolutions.get(dimensions,0)+1  
#                     format_count = img.format
#                     formats[format_count] = formats.get(format_count,0)+1
#                     color_count = img.mode
#                     colors[color_count] = colors.get(color_count,0)+1  
#             except Exception as e:
#                 corrupted_images.append(file)
#                 print(f"Error occurred while processing {file}: {e}")
# print(resolutions)
# print(formats)
# print(colors)
# print(corrupted_images)
