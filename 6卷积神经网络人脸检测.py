import dlib
import cv2

# opencv可以直接通过readnet来读取神经网络。  dlib也可以的。
cnn_face_detector = dlib.cnn_face_detection_model_v1("mmod_human_face_detector.dat")

img = cv2.imread("people1.png")

faces = cnn_face_detector(img, 0)  # 检测人脸

for d in faces:
    # 计算每个人脸的位置
    rect = d.rect
    left = rect.left()
    top = rect.top()
    right = rect.right()
    bottom = rect.bottom()
    # 绘制人脸对应的矩形框
    cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 0), 3)
cv2.imshow("result", img)
k = cv2.waitKey()
cv2.destroyAllWindows()

