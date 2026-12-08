
import numpy as np
import json
from pathlib import Path

# ==========================================
# 1. 基本配置
# ==========================================

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

LABELS = [
    "你好", "谢谢", "再见", "对不起", "帮助",
    "我", "你", "好", "学习", "吃饭"
]

EXPECTED_SHAPE = (30, 126)

# 训练集比例
TRAIN_RATIO = 0.8

# 固定随机种子，保证每次划分结果一致
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. 初始化数据
# ==========================================

X_train_list = []
y_train_list = []

X_test_list = []
y_test_list = []

rng = np.random.default_rng(RANDOM_SEED)

print("=" * 55)
print("中国手语数据集划分程序")
print("=" * 55)

# ==========================================
# 3. 按类别划分训练集和测试集
# ==========================================

for label_index, label in enumerate(LABELS):

    folder = DATA_DIR / label

    files = sorted(folder.glob("sample_*.npy"))

    samples = []

    # 读取当前类别的全部数据
    for file in files:

        data = np.load(file)

        if data.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"数据形状错误：{file}，"
                f"实际形状：{data.shape}"
            )

        samples.append(data)

    samples = np.asarray(
        samples,
        dtype=np.float32
    )

    if len(samples) < 2:
        raise ValueError(
            f"{label} 类别的数据不足，无法划分！"
        )

    # 随机打乱当前类别的数据
    indices = rng.permutation(len(samples))

    train_count = int(
        len(samples) * TRAIN_RATIO
    )

    train_indices = indices[:train_count]
    test_indices = indices[train_count:]

    # 保存训练数据
    X_train_list.extend(samples[train_indices])
    y_train_list.extend(
        [label_index] * len(train_indices)
    )

    # 保存测试数据
    X_test_list.extend(samples[test_indices])
    y_test_list.extend(
        [label_index] * len(test_indices)
    )

    print(
        f"{label}：训练集 {len(train_indices)} 组，"
        f"测试集 {len(test_indices)} 组"
    )

# ==========================================
# 4. 转换为 NumPy 数组
# ==========================================

X_train = np.asarray(
    X_train_list,
    dtype=np.float32
)

y_train = np.asarray(
    y_train_list,
    dtype=np.int64
)

X_test = np.asarray(
    X_test_list,
    dtype=np.float32
)

y_test = np.asarray(
    y_test_list,
    dtype=np.int64
)

# 再次随机打乱训练集和测试集
train_order = rng.permutation(len(X_train))

X_train = X_train[train_order]
y_train = y_train[train_order]

test_order = rng.permutation(len(X_test))

X_test = X_test[test_order]
y_test = y_test[test_order]

# ==========================================
# 5. 保存数据集
# ==========================================

np.savez_compressed(
    OUTPUT_DIR / "sign_language_dataset.npz",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    labels=np.asarray(LABELS)
)

# 保存类别名称与数字编号的对应关系
with open(
    OUTPUT_DIR / "labels.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            str(i): label
            for i, label in enumerate(LABELS)
        },
        f,
        ensure_ascii=False,
        indent=4
    )

# ==========================================
# 6. 输出检查结果
# ==========================================

print("=" * 55)
print("数据集划分完成！")

print("训练集形状：", X_train.shape)
print("训练标签形状：", y_train.shape)

print("测试集形状：", X_test.shape)
print("测试标签形状：", y_test.shape)

print("训练样本数量：", len(X_train))
print("测试样本数量：", len(X_test))

print("保存目录：", OUTPUT_DIR)

print("=" * 55)
