
import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path


# ==========================================
# 1. 项目基本配置
# ==========================================

MODEL_PATH = "models/hand_landmarker.task"

# 每组采集30帧
SEQUENCE_LENGTH = 30

# 最多检测两只手
NUM_HANDS = 2

# 至少25帧检测到手才保存
MIN_VALID_FRAMES = 25

# 采集前倒计时（秒）
COUNTDOWN_SECONDS = 3

# 每种手语目标样本数量
TARGET_SAMPLES = 100

# 十种中国手语
LABELS = {
    "1": "你好",
    "2": "谢谢",
    "3": "再见",
    "4": "对不起",
    "5": "帮助",
    "6": "我",
    "7": "你",
    "8": "好",
    "9": "学习",
    "0": "吃饭"
}

# 数据保存目录
DATA_DIR = Path("data/raw")

for label in LABELS.values():
    (DATA_DIR / label).mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# 2. 初始化MediaPipe
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=NUM_HANDS,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# ==========================================
# 3. 提取双手关键点
# ==========================================

def extract_keypoints(result):

    # 左手21点 + 右手21点
    # 每个点包含x、y、z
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

    # 转换为126维特征
    return features.reshape(126)


# ==========================================
# 4. 获取已采集样本数量
# ==========================================

def get_sample_count(label):

    folder = DATA_DIR / label

    return len(
        list(folder.glob("sample_*.npy"))
    )


# ==========================================
# 5. 获取下一个安全文件编号
# ==========================================

def get_next_sample_number(label):

    folder = DATA_DIR / label

    existing_files = list(
        folder.glob("sample_*.npy")
    )

    numbers = []

    for file in existing_files:

        try:
            number = int(
                file.stem.split("_")[-1]
            )

            numbers.append(number)

        except ValueError:
            continue

    if not numbers:
        return 1

    return max(numbers) + 1


# ==========================================
# 6. 保存数据
# ==========================================

def save_sample(label, frame_buffer):

    data = np.asarray(
        frame_buffer,
        dtype=np.float32
    )

    # 检查数据形状
    expected_shape = (
        SEQUENCE_LENGTH,
        126
    )

    if data.shape != expected_shape:

        print(
            f"数据形状错误：{data.shape}"
        )

        return False

    # 检查是否存在异常数值
    if not np.isfinite(data).all():

        print("数据中存在异常数值，取消保存！")

        return False

    # 获取安全编号
    sample_number = get_next_sample_number(label)

    label_folder = DATA_DIR / label

    save_path = (
        label_folder /
        f"sample_{sample_number:04d}.npy"
    )

    np.save(save_path, data)

    print("=" * 45)
    print(f"成功保存手语：{label}")
    print(f"样本编号：{sample_number}")
    print(f"数据形状：{data.shape}")
    print(f"保存位置：{save_path}")
    print("=" * 45)

    return True


# ==========================================
# 7. 主程序
# ==========================================

def main():

    # 打开摄像头
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("无法打开摄像头，请检查摄像头连接！")

        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        1280
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        720
    )

    # 当前选择的手语
    current_label = None

    # 采集状态
    recording = False

    # 倒计时开始时间
    countdown_start = None

    # 数据缓存
    frame_buffer = []

    # 有效帧数量
    valid_frames = 0

    # 时间戳
    start_time = time.time()

    last_timestamp = -1

    print("=" * 50)
    print("中国手语智能数据采集系统 V1.0")
    print("=" * 50)

    for key, label in LABELS.items():

        print(
            f"按 {key} 键：选择【{label}】"
        )

    print("-" * 50)
    print("按 SPACE 键：开始采集")
    print("按 Q 键：退出程序")
    print("=" * 50)

    try:

        with HandLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                # ==================================
                # 读取摄像头
                # ==================================

                success, frame = cap.read()

                if not success:

                    print("无法读取摄像头画面！")

                    break

                # 镜像显示
                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                # BGR转RGB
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

                # ==================================
                # MediaPipe手部检测
                # ==================================

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                hand_count = len(
                    result.hand_landmarks
                )

                keypoints = extract_keypoints(
                    result
                )

                # ==================================
                # 绘制手部关键点和骨架
                # ==================================

                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20),
                    (0, 17)
                ]

                for hand_landmarks in result.hand_landmarks:

                    # 绘制骨架连线
                    for connection in connections:
                        start_point = hand_landmarks[connection[0]]
                        end_point = hand_landmarks[connection[1]]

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

                    # 绘制关键点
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

                # ==================================
                # 倒计时
                # ==================================

                if countdown_start is not None:

                    elapsed = (
                        time.time() - countdown_start
                    )

                    remaining = (
                        COUNTDOWN_SECONDS - int(elapsed)
                    )

                    if remaining > 0:

                        cv2.putText(
                            frame,
                            f"Get Ready: {remaining}",
                            (width // 2 - 150, height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2,
                            (0, 165, 255),
                            4
                        )

                    else:

                        countdown_start = None

                        recording = True

                        frame_buffer = []

                        valid_frames = 0

                        print(
                            f"开始采集【{current_label}】..."
                        )

                # ==================================
                # 正在采集数据
                # ==================================

                if recording:

                    frame_buffer.append(keypoints)

                    if hand_count > 0:

                        valid_frames += 1

                    progress = len(frame_buffer)

                    cv2.putText(
                        frame,
                        f"Recording: {progress}/{SEQUENCE_LENGTH}",
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Valid Frames: {valid_frames}",
                        (20, 155),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                    # 采集满30帧
                    if progress >= SEQUENCE_LENGTH:

                        recording = False

                        if valid_frames >= MIN_VALID_FRAMES:

                            save_sample(
                                current_label,
                                frame_buffer
                            )

                        else:

                            print(
                                "本组有效帧不足25帧，"
                                "数据未保存，请重新采集！"
                            )

                        frame_buffer = []

                        valid_frames = 0

                # ==================================
                # 显示当前状态
                # ==================================

                cv2.putText(
                    frame,
                    f"Hands: {hand_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                if current_label is not None:

                    count = get_sample_count(
                        current_label
                    )

                    cv2.putText(
                        frame,
                        f"Class: {current_label}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Samples: {count}/{TARGET_SAMPLES}",
                        (20, 200),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 0),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "Select a class: 1-9 or 0",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                # 操作提示
                cv2.putText(
                    frame,
                    "SPACE: Record | Q: Quit",
                    (20, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                # 显示摄像头
                cv2.imshow(
                    "Chinese Sign Language Data Collection",
                    frame
                )

                # ==================================
                # 键盘控制
                # ==================================

                key = cv2.waitKey(1) & 0xFF

                # 判断当前是否正在倒计时或采集
                busy = recording or countdown_start is not None

                # 退出程序
                if key == ord("q"):
                 break

                # 选择手语类别
                elif not busy and key in [ord(k) for k in LABELS]:

                    selected_key = chr(key)

                    current_label = LABELS[selected_key]

                    count = get_sample_count(current_label)

                    print("\n" + "=" * 40)
                    print(f"当前选择：{current_label}")
                    print(f"已经采集：{count}/{TARGET_SAMPLES}")
                    print("=" * 40)

                # 开始采集
                elif key == 32 and not busy:

                    if current_label is None:

                        print("请先选择一种手语类别！")

                    else:

                        countdown_start = time.time()

                        print(
                            f"即将采集【{current_label}】，"
                            f"{COUNTDOWN_SECONDS}秒后开始！"
                        )
    except Exception as e:

        print("程序运行出现错误：", e)

    finally:

        cap.release()

        cv2.destroyAllWindows()

        print("摄像头已关闭，程序结束！")
if __name__ == "__main__":
    main()