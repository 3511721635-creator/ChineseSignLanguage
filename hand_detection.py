
import cv2
import mediapipe as mp
import time


# ==============================
# 1. 基本配置
# ==============================

MODEL_PATH = "models/hand_landmarker.task"

# 最多检测两只手
NUM_HANDS = 2

# 手部21个关键点之间的连接关系
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==============================
# 2. 初始化 MediaPipe
# ==============================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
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


# ==============================
# 3. 绘制手部关键点和骨架
# ==============================

def draw_hand(frame, hand_landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # 绘制骨架连线
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # 绘制21个关键点
    for point in points:

        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            -1
        )


# ==============================
# 4. 主程序：摄像头实时检测
# ==============================

def main():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("无法打开摄像头，请检查摄像头连接！")
        return

    print("摄像头启动成功！")
    print("正在进行实时手部检测...")
    print("按 Q 键退出程序。")

    start_time = time.time()

    try:

        with HandLandmarker.create_from_options(options) as landmarker:

            while True:

                success, frame = cap.read()

                if not success:
                    print("无法读取摄像头画面！")
                    break

                # 镜像显示
                frame = cv2.flip(frame, 1)

                # BGR 转换为 RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # 转换为 MediaPipe 图像
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # 生成视频时间戳
                timestamp_ms = int(
                    (time.time() - start_time) * 1000
                )

                # 执行手部检测
                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # 绘制检测结果
                hand_count = len(result.hand_landmarks)

                for hand_landmarks in result.hand_landmarks:

                    draw_hand(frame, hand_landmarks)

                # 显示检测数量
                cv2.putText(
                    frame,
                    f"Hands Detected: {hand_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                # 显示画面
                cv2.imshow(
                    "Chinese Sign Language Detection",
                    frame
                )

                # 按 Q 退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("摄像头已关闭，程序结束。")


# ==============================
# 5. 程序入口
# ==============================

if __name__ == "__main__":
    main()
