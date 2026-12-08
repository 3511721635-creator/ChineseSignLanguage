
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import time

from pathlib import Path
from collections import deque
from PIL import Image, ImageDraw, ImageFont


# ==========================================
# 1. 基本配置
# ==========================================

MODEL_PATH = "models/sign_language_lstm.keras"
HAND_MODEL_PATH = "models/hand_landmarker.task"
LABEL_PATH = "data/processed/labels.json"

SEQUENCE_LENGTH = 30
NUM_HANDS = 2

# 预测置信度低于该值时显示未确定
CONFIDENCE_THRESHOLD = 0.60

# 每隔几帧进行一次预测
PREDICT_INTERVAL = 5


# ==========================================
# 2. 加载模型和类别
# ==========================================

print("正在加载手语识别模型...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    labels = json.load(f)

print("模型加载成功！")
print("手语类别：", labels)


# ==========================================
# 3. 初始化 MediaPipe
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=NUM_HANDS,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# ==========================================
# 4. 提取双手关键点
# ==========================================

def extract_keypoints(result):

    # 左手21点 + 右手21点
    features = np.zeros(
        (2, 21, 3),
        dtype=np.float32
    )

    for index, hand_landmarks in enumerate(
        result.hand_landmarks
    ):

        handedness = (
            result.handedness[index][0].category_name
        )

        if handedness.lower() == "left":
            hand_index = 0

        elif handedness.lower() == "right":
            hand_index = 1

        else:
            hand_index = index

        for point_index, landmark in enumerate(
            hand_landmarks
        ):

            features[hand_index, point_index] = [
                landmark.x,
                landmark.y,
                landmark.z
            ]

    return features.reshape(126)


# ==========================================
# 5. 中文文字绘制
# ==========================================

def draw_chinese_text(
    frame,
    text,
    position,
    font_size=32,
    color=(0, 255, 0)
):

    image = Image.fromarray(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype(
            "C:/Windows/Fonts/msyh.ttc",
            font_size
        )

    except OSError:
        font = ImageFont.truetype(
            "C:/Windows/Fonts/simhei.ttf",
            font_size
        )

    # OpenCV颜色是BGR，PIL颜色是RGB
    rgb_color = (
        color[2],
        color[1],
        color[0]
    )

    draw.text(
        position,
        text,
        font=font,
        fill=rgb_color
    )

    return cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )


# ==========================================
# 6. 主程序
# ==========================================

def main():

    print("\n正在打开摄像头...")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("无法打开摄像头！")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 保存最近30帧关键点
    frame_buffer = deque(
        maxlen=SEQUENCE_LENGTH
    )

    # 保存最近几次预测结果
    prediction_buffer = deque(
        maxlen=5
    )

    predicted_label = "等待手势..."
    confidence = 0.0

    frame_count = 0

    start_time = time.time()
    last_timestamp = -1

    print("=" * 45)
    print("中国手语实时识别系统")
    print("=" * 45)
    print("请将双手放入摄像头画面中")
    print("按 Q 键退出程序")
    print("=" * 45)

    try:

        with HandLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                # ------------------------------
                # 读取摄像头
                # ------------------------------

                success, frame = cap.read()

                if not success:
                    print("摄像头读取失败！")
                    break

                # 与采集程序保持一致：镜像
                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # 生成递增时间戳
                timestamp_ms = max(
                    last_timestamp + 1,
                    int(
                        (time.time() - start_time) * 1000
                    )
                )

                last_timestamp = timestamp_ms

                # ------------------------------
                # MediaPipe手部检测
                # ------------------------------

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                hand_count = len(
                    result.hand_landmarks
                )

                keypoints = extract_keypoints(result)

                # ------------------------------
                # 绘制手部骨架
                # ------------------------------

                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20),
                    (0, 17)
                ]

                for hand_landmarks in result.hand_landmarks:

                    for connection in connections:

                        start_point = hand_landmarks[
                            connection[0]
                        ]

                        end_point = hand_landmarks[
                            connection[1]
                        ]

                        x1 = int(start_point.x * width)
                        y1 = int(start_point.y * height)

                        x2 = int(end_point.x * width)
                        y2 = int(end_point.y * height)

                        cv2.line(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                    for landmark in hand_landmarks:

                        x = int(landmark.x * width)
                        y = int(landmark.y * height)

                        cv2.circle(
                            frame,
                            (x, y),
                            4,
                            (0, 0, 255),
                            -1
                        )

                # ------------------------------
                # 收集连续30帧
                # ------------------------------

                frame_buffer.append(keypoints)

                frame_count += 1

                # ------------------------------
                # 模型预测
                # ------------------------------

                if (
                    len(frame_buffer) == SEQUENCE_LENGTH
                    and frame_count % PREDICT_INTERVAL == 0
                ):

                    input_data = np.array(
                        frame_buffer,
                        dtype=np.float32
                    )

                    input_data = np.expand_dims(
                        input_data,
                        axis=0
                    )

                    probabilities = model.predict(
                        input_data,
                        verbose=0
                    )[0]

                    prediction_buffer.append(
                        probabilities
                    )

                    # 对最近5次预测结果取平均
                    average_probabilities = np.mean(
                        prediction_buffer,
                        axis=0
                    )

                    predicted_index = int(
                        np.argmax(average_probabilities)
                    )

                    confidence = float(
                        average_probabilities[predicted_index]
                    )

                    if confidence >= CONFIDENCE_THRESHOLD:

                        predicted_label = labels[
                            str(predicted_index)
                        ]

                    else:

                        predicted_label = "暂无法确定"

                # ------------------------------
                # 显示识别信息
                # ------------------------------

                cv2.putText(
                    frame,
                    f"Hands: {hand_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Frames: {len(frame_buffer)}/30",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

                frame = draw_chinese_text(
                    frame,
                    "识别结果：" + predicted_label,
                    (20, 120),
                    36,
                    (0, 255, 0)
                )

                frame = draw_chinese_text(
                    frame,
                    f"置信度：{confidence * 100:.1f}%",
                    (20, 175),
                    28,
                    (0, 255, 255)
                )

                cv2.putText(
                    frame,
                    "Press Q to Quit",
                    (20, 230),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "Chinese Sign Language Recognition",
                    frame
                )

                # ------------------------------
                # 键盘控制
                # ------------------------------

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

    except Exception as e:

        print("程序运行出现错误：", e)

    finally:

        cap.release()

        cv2.destroyAllWindows()

        print("摄像头已关闭，程序结束！")


if __name__ == "__main__":
    main()
