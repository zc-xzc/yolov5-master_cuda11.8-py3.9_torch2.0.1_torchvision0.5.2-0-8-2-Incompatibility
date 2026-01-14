
from PIL import Image
import os

def convert_gifs_to_png(image_dir, output_format="PNG"):
    """
    将指定目录中的所有GIF图像转换为指定格式。
    :param image_dir: 包含GIF图像的目录
    :param output_format: 输出格式，如 "PNG" 或 "JPEG"
    """
    converted_files = 0

    for filename in os.listdir(image_dir):
        if filename.endswith('.gif'):
            gif_path = os.path.join(image_dir, filename)
            output_path = os.path.join(image_dir, filename.replace('.gif', f'.{output_format.lower()}'))

            try:
                img = Image.open(gif_path)
                img.convert('RGB').save(output_path, output_format)
                os.remove(gif_path)  # 删除原始GIF文件（可选）
                converted_files += 1
            except Exception as e:
                print(f"Failed to convert {filename}: {e}")

    print(f"Converted {converted_files} GIF files to {output_format} format.")

# 使用示例
image_directory = "D:/yolov5-master/dataset/dataset_all/train/images"  # 替换为你的图像目录
convert_gifs_to_png(image_directory)