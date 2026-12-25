# This File is Mainly Focused on : Dataset path verification,image counting,format inspection,resolution,resolution analysis,colour mode inspection,corrupted image detection,aspect ratio analysis,file size analysis,pixel intensity 



from pathlib import Path
from PIL import Image
import hashlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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

# print("Total images:", sum(len(files) for files in image_hashes.values()))
# print("Unique images:", len(image_hashes))
# print("Duplicate groups:", len(duplicates))
# print("Duplicate files:", sum(len(files) for files in duplicates))
# print("Duplicates:", duplicates)


aspect_ratios = {}
file_sizes = []


for folder in DATASET_ROOT.iterdir():
    if folder.is_dir():
        for file in folder.iterdir():
            if file.is_file():
                try:
                    with Image.open(file) as img:
                        aspect_ratio = round(img.width/img.height,2)
                        aspect_ratios[aspect_ratio] = aspect_ratios.get(aspect_ratio,0)+1
                    
                    size_kb = file.stat().st_size / 1024
                    file_sizes.append(size_kb)
                except Exception as e:
                    print(f"Error processing {file.name}:{e}")
                    
            
# print("Aspect ratio distribution : ",aspect_ratios)
# print("Minimum file size : ",min(file_sizes),"KB")
# print("Maximum file size : ",max(file_sizes),"KB")
# print("Average file size : ",sum(file_sizes)/len(file_sizes),"KB")




# class_folder = next(DATASET_ROOT.iterdir())
# img_path = next(class_folder.iterdir())
# img = Image.open(img_path).convert("RGB")

# img_array = np.array(img)
# print(img_array)
# print("Array Shape: ",img_array.shape)
# print("Array Type: ",img_array.dtype)
# print("Min intesity: ",np.min(img_array))
# print("Max intestiy: ",np.max(img_array))
# print("Mean intensity: ",np.mean(img_array))

min_intensities = []
max_intensities = []
mean_intensities = []

for folder in DATASET_ROOT.iterdir():
    if folder.is_dir():
        for file in folder.iterdir():
            with Image.open(file).convert("RGB") as img:
                img_array = np.array(img)
                min_intensities.append(np.min(img_array))
                max_intensities.append(np.max(img_array))
                mean_intensities.append(np.mean(img_array))


print(f"List of Max intensities is : {max_intensities}")
print(f"List of Min intentsities is : {min_intensities}")
print(f"List of Mean intensities is : {mean_intensities}")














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
