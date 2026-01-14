# 1. 检查和修正标注数据的脚本
# 这个脚本会检查标注文件中的坐标是否在 [0, 1] 范围内，并自动修正超出范围的坐标。如果某个标注文件中存在无法修正的问题，脚本会记录下来供你手动检查。
import os

def check_and_fix_labels(label_dir):
    """
    检查并修正标注文件中的坐标。
    :param label_dir: 标注文件所在的目录
    """
    fixed_labels = 0
    problematic_files = []

    for filename in os.listdir(label_dir):
        if filename.endswith('.txt'):
            label_path = os.path.join(label_dir, filename)
            lines = []
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    values = line.strip().split()
                    if len(values) != 5:
                        print(f"Invalid format in {filename}: {line.strip()}")
                        problematic_files.append(filename)
                        continue

                    class_id, x_center, y_center, width, height = values
                    x_center, y_center, width, height = map(float, [x_center, y_center, width, height])

                    # 修正超出范围的坐标
                    x_center = max(0, min(x_center, 1))
                    y_center = max(0, min(y_center, 1))
                    width = max(0, min(width, 1))
                    height = max(0, min(height, 1))

                    lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

            if len(lines) != 0:
                with open(label_path, 'w') as f:
                    f.writelines(lines)
                fixed_labels += 1

    print(f"Fixed {fixed_labels} label files.")
    if problematic_files:
        print("The following files have issues and need manual inspection:")
        for file in problematic_files:
            print(file)

# 使用示例
label_directory = "D:/yolov5-master/dataset/dataset_all/train/labels"  # 替换为你的标注文件目录
check_and_fix_labels(label_directory)