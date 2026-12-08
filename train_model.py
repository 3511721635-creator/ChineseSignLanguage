
import numpy as np
import tensorflow as tf
from pathlib import Path

# ==========================================
# 1. 基本配置
# ==========================================

DATA_PATH = Path("data/processed/sign_language_dataset.npz")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "sign_language_lstm.keras"

EPOCHS = 50
BATCH_SIZE = 32

# 固定随机种子，方便复现实验
np.random.seed(42)
tf.random.set_seed(42)


# ==========================================
# 2. 加载数据集
# ==========================================

print("正在加载数据集...")

data = np.load(DATA_PATH)

X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"].astype(np.int32)

X_test = data["X_test"].astype(np.float32)
y_test = data["y_test"].astype(np.int32)

num_classes = int(max(y_train.max(), y_test.max()) + 1)

print("数据加载完成！")
print("训练集特征形状：", X_train.shape)
print("训练集标签形状：", y_train.shape)
print("测试集特征形状：", X_test.shape)
print("测试集标签形状：", y_test.shape)
print("手语类别数量：", num_classes)


# ==========================================
# 3. 建立 LSTM 模型
# ==========================================

print("\n正在建立 LSTM 模型...")

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30, 126)),

    tf.keras.layers.LSTM(128, return_sequences=True),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(
        num_classes,
        activation="softmax"
    )
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================
# 4. 设置模型保存和提前停止
# ==========================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True
    )
]


# ==========================================
# 5. 开始训练
# ==========================================

print("\n开始训练模型，请耐心等待...")

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=callbacks,
    shuffle=True
)


# ==========================================
# 6. 使用测试集评估模型
# ==========================================

print("\n正在使用测试集评估模型...")

best_model = tf.keras.models.load_model(MODEL_PATH)

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n========== 模型评估结果 ==========")
print(f"测试集损失：{test_loss:.4f}")
print(f"测试集准确率：{test_accuracy * 100:.2f}%")


# ==========================================
# 7. 输出混淆矩阵
# ==========================================

y_pred = np.argmax(
    best_model.predict(X_test, verbose=0),
    axis=1
)

confusion_matrix = np.zeros(
    (num_classes, num_classes),
    dtype=np.int32
)

np.add.at(confusion_matrix, (y_test, y_pred), 1)

print("\n========== 混淆矩阵 ==========")
print(confusion_matrix)

print("\n模型训练和评估完成！")
print("模型保存位置：", MODEL_PATH)
