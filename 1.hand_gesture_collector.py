import cv2
import mediapipe as mp
import numpy as np
import os
import json

# 初始化MediaPipe手部检测
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# 手势类别和保存路径
GESTURE_CLASSES = {
    0: "fist",  # 拳头
    1: "open_hand",  # 张开的手
    2: "point",  # 指向
    3: "peace",  # 剪刀手
    4: "ok"  # OK手势
}

DATA_DIR = "gesture_data"

# 创建数据目录
for cls in GESTURE_CLASSES.values():
    os.makedirs(os.path.join(DATA_DIR, cls), exist_ok=True)


def collect_gesture_data():
    """采集手势数据，提取21个关键点的三维坐标"""
    cap = cv2.VideoCapture(0)  # 使用默认摄像头

    # 显示手势类别说明
    print("手势类别:")
    for key, value in GESTURE_CLASSES.items():
        print(f"{key}: {value}")
    print("按对应的数字键收集数据，按q退出")

    # 初始化计数器，记录每个类别的样本数量
    counters = {cls: 0 for cls in GESTURE_CLASSES.values()}

    with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("无法获取摄像头画面")
                break

            # 转换为RGB并处理
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)

            # 转换回BGR用于显示
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # 检测到手部
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # 绘制手部关键点
                    mp_drawing.draw_landmarks(
                        image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # 提取21个关键点的三维坐标
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        # 存储x, y, z坐标
                        landmarks.append([lm.x, lm.y, lm.z])

                    # 显示当前各类别样本数量
                    info_text = " | ".join([f"{cls}: {count}" for cls, count in counters.items()])
                    cv2.putText(image, info_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 显示画面
            cv2.imshow('Gesture Collection (Press number key to save, q to exit)', image)

            # 键盘事件处理
            key = cv2.waitKey(5) & 0xFF
            if key == ord('q'):
                break
            # 按数字键保存对应类别的数据
            elif chr(key) in [str(k) for k in GESTURE_CLASSES.keys()]:
                cls_idx = int(chr(key))
                cls_name = GESTURE_CLASSES[cls_idx]

                if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
                    # 保存关键点数据
                    counters[cls_name] += 1
                    data = {
                        "class": cls_name,
                        "class_index": cls_idx,
                        "landmarks": landmarks,
                        "timestamp": str(np.datetime64('now'))
                    }

                    # 保存为JSON文件
                    filename = f"{cls_name}_{counters[cls_name]}.json"
                    filepath = os.path.join(DATA_DIR, cls_name, filename)
                    with open(filepath, 'w') as f:
                        json.dump(data, f, indent=2)

                    print(f"已保存 {cls_name} 样本 #{counters[cls_name]}")
                else:
                    print("未检测到手部，请将手放在摄像头前")

    cap.release()
    cv2.destroyAllWindows()

    # 打印最终收集的样本数量
    print("\n数据收集完成!")
    print("样本数量统计:")
    for cls, count in counters.items():
        print(f"{cls}: {count}个样本")


if __name__ == "__main__":
    collect_gesture_data()
