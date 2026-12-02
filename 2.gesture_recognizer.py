import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import seaborn as sns

# 数据目录和手势类别（需与采集程序一致）
DATA_DIR = "gesture_data"
GESTURE_CLASSES = {
    0: "fist",  # 拳头
    1: "open_hand",  # 张开的手
    2: "point",  # 指向
    3: "peace",  # 剪刀手
    4: "ok"  # OK手势
}


def load_gesture_data():
    """加载手势数据并转换为特征向量"""
    X = []  # 特征向量
    y = []  # 标签

    # 遍历每个手势类别目录
    for cls_idx, cls_name in GESTURE_CLASSES.items():
        cls_dir = os.path.join(DATA_DIR, cls_name)
        if not os.path.exists(cls_dir):
            print(f"警告: 类别 {cls_name} 的数据目录不存在")
            continue

        # 加载该类别的所有样本
        for filename in os.listdir(cls_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(cls_dir, filename)
                with open(filepath, 'r') as f:
                    data = json.load(f)

                # 将21个关键点的3D坐标展平为一维向量 (21*3=63维)
                landmarks = data["landmarks"]
                feature_vector = []
                for lm in landmarks:
                    feature_vector.extend(lm)  # 添加x, y, z坐标

                X.append(feature_vector)
                y.append(cls_idx)

    print(f"加载完成! 共 {len(X)} 个样本，每个样本 {len(X[0]) if X else 0} 维特征")
    return np.array(X), np.array(y)


def train_and_evaluate_models():
    """训练多种传统机器学习模型并评估性能"""
    # 加载数据
    X, y = load_gesture_data()
    if len(X) == 0:
        print("没有数据可用于训练，请先采集数据")
        return

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 保存标准化器
    joblib.dump(scaler, "scaler.pkl")

    # 定义要训练的模型
    models = {
        "K近邻分类器": KNeighborsClassifier(n_neighbors=5),
        "支持向量机": SVC(kernel='rbf', gamma='scale'),
        "决策树": DecisionTreeClassifier(max_depth=10),
        "随机森林": RandomForestClassifier(n_estimators=100)
    }

    # 训练并评估每个模型
    best_accuracy = 0
    best_model = None
    best_model_name = ""

    print("\n模型训练和评估结果:")
    for name, model in models.items():
        # 训练模型
        model.fit(X_train_scaled, y_train)

        # 预测
        y_pred = model.predict(X_test_scaled)

        # 评估
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n{name} 准确率: {accuracy:.4f}")
        print("分类报告:")
        print(classification_report(
            y_test, y_pred,
            target_names=GESTURE_CLASSES.values()
        ))

        # 保存表现最好的模型
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    # 保存最佳模型
    joblib.dump(best_model, "best_gesture_model.pkl")
    print(f"\n最佳模型是: {best_model_name}，准确率: {best_accuracy:.4f}")
    print("最佳模型已保存为 best_gesture_model.pkl")
    print("特征标准化器已保存为 scaler.pkl")

    # 绘制最佳模型的混淆矩阵
    y_pred_best = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred_best)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=GESTURE_CLASSES.values(),
                yticklabels=GESTURE_CLASSES.values())
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'{best_model_name} 混淆矩阵 (准确率: {best_accuracy:.4f})')
    plt.savefig('confusion_matrix.png')
    print("混淆矩阵已保存为 confusion_matrix.png")
    plt.close()


def real_time_recognition():
    """实时手势识别"""
    import cv2
    import mediapipe as mp

    # 加载模型和标准化器
    try:
        model = joblib.load("best_gesture_model.pkl")
        scaler = joblib.load("scaler.pkl")
    except FileNotFoundError:
        print("未找到模型文件，请先训练模型")
        return

    # 初始化MediaPipe手部检测
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7) as hands:

        print("实时手势识别开始，按q退出")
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

                    # 提取21个关键点的三维坐标并转换为特征向量
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])

                    # 标准化特征
                    landmarks_scaled = scaler.transform([landmarks])

                    # 预测手势
                    prediction = model.predict(landmarks_scaled)
                    predicted_class = GESTURE_CLASSES[prediction[0]]

                    # 获取预测概率
                    if hasattr(model, 'predict_proba'):
                        probabilities = model.predict_proba(landmarks_scaled)[0]
                        max_prob = max(probabilities) * 100
                        display_text = f"{predicted_class} ({max_prob:.1f}%)"
                    else:
                        display_text = predicted_class

                    # 在画面上显示结果
                    cv2.putText(image, display_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 显示画面
            cv2.imshow('Real-time Gesture Recognition (q to exit)', image)

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("实时识别结束")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='手势识别程序')
    parser.add_argument('--train', action='store_true', help='训练模型')
    parser.add_argument('--recognize', action='store_true', help='实时识别')

    args = parser.parse_args()

    if args.train:
        train_and_evaluate_models()
    elif args.recognize:
        real_time_recognition()
    else:
        print("请指定操作: --train 训练模型 或 --recognize 实时识别")
