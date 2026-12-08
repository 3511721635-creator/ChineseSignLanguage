
import numpy as np
from pathlib import Path

# 数据集目录
DATA_DIR = Path("data/raw")

# 十种手语
LABELS = [
    "你好", "谢谢", "再见", "对不起", "帮助",
    "我", "你", "好", "学习", "吃饭"
]

# 每组数据的预期形状
EXPECTED_SHAPE = (30, 126)

print("=" * 55)
print("中国手语数据集检查程序")
print("=" * 55)

total_samples = 0
total_errors = 0

for label in LABELS:

    folder = DATA_DIR / label
    files = sorted(folder.glob("sample_*.npy"))

    valid_count = 0
    error_count = 0

    for file in files:
        try:
            data = np.load(file)

            if data.shape != EXPECTED_SHAPE:
                print(f"形状错误：{file}")
                error_count += 1
                continue

            if not np.isfinite(data).all():
                print(f"异常数值：{file}")
                error_count += 1
                continue

            valid_count += 1

        except Exception as e:
            print(f"文件读取失败：{file}，原因：{e}")
            error_count += 1

    total_samples += valid_count
    total_errors += error_count

    print(
        f"{label}：有效 {valid_count} 组，"
        f"异常 {error_count} 组"
    )

print("=" * 55)
print(f"有效样本总数：{total_samples}")
print(f"异常文件总数：{total_errors}")

if total_samples == 1000 and total_errors == 0:
    print("检查通过！可以进入模型训练阶段。")
else:
    print("检查未完全通过，请先处理数据问题。")

print("=" * 55)
