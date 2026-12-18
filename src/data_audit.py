from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT/"dataset"/"raw"/"data"


for folders in DATASET_ROOT.iterdir():
    jpg_count = 0
    png_count = 0
    jpeg_count = 0
    # print(f"{i.name} : {len(list(i.iterdir()))}")
    for file in folders.iterdir():
        if not file.is_file():
            continue
        
        if file.suffix.lower() == ".jpg":
            jpg_count += 1
        elif file.suffix.lower() == ".jpeg":
            jpeg_count+=1
        elif file.suffix.lower() == ".png":
            png_count+=1
    total = jpeg_count+jpg_count+png_count
    print(f"{folders.name} : ")
    print(f"--jpg: {jpg_count}")
    print(f"--jpeg : {jpeg_count}")
    print(f"--png : {png_count}")
    print(f"--Total : {total}")