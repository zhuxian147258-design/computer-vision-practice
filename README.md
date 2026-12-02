# 计算机视觉练习

基于 OpenCV 与预训练模型的视觉练习：手势数据采集与识别、人体姿态检测、人脸关键点、表情识别、年龄性别预测。

> 个人项目归档：代码由本机工程整理而来，数据集 / 模型权重 / 虚拟环境 / 密钥均未包含。

## 目录结构

```
├── .git/
├── .gitignore
├── 1.hand_gesture_collector.py
├── 1手部检测.py
├── 2.gesture_recognizer.py
├── 2手势识别.py
├── 3姿态检测.py
├── 4脸部关键点检测.py
├── 5表情识别.py
├── 6卷积神经网络人脸检测.py
├── 8年龄性别预测.py
├── deploy_age.prototxt
├── deploy_gender.prototxt
├── opencv_face_detector.pbtxt
├── README.md
├── 年龄性别+表情识别+疲劳检测.py
├── 换脸.py
├── 视频换脸.py
```

## 运行

`pip install opencv-python mediapipe numpy`；部分示例需要 caffemodel / 模型压缩包（未随仓库提供）

## 说明

- 归档时只保留源码与小型配置 / 文档，大文件（数据、权重、视频）已排除。
- 原始 README（如有）保留为 `README.original.md`，其中的本机绝对路径仅作参考。
