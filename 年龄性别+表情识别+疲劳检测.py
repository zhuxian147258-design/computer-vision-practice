import numpy as np
import dlib
import cv2
from sklearn.metrics.pairwise import euclidean_distances
from PIL import Image, ImageDraw, ImageFont


# =====模型初始化========
# 模型(网络模型/预训练模型):face/age/gender(脸、年龄、性别)
faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"
ageProto = "deploy_age.prototxt"
ageModel = "age_net.caffemodel"
genderProto = "deploy_gender.prototxt"
genderModel = "gender_net.caffemodel"
# 加载网络
ageNet = cv2.dnn.readNet(ageModel, ageProto)  # 模型的权重参数、模型的配置。年龄
genderNet = cv2.dnn.readNet(genderModel, genderProto)  # 性别
faceNet = cv2.dnn.readNet(faceModel, faceProto)  # 人脸
# ============变量初始化==============
# 年龄段和性别
ageList = ['0-2岁', '4-6岁', '8-12岁', '15-20岁', '25-32岁', '38-43岁', '48-53岁', '60-100岁']
genderList = ['男性', '女性']
mean = (78.4263377603, 87.7689143744, 114.895847746)  # 模型均值
# ========自定义函数，获取人脸包围框===============
def getBoxes(net, frame):
    frameHeight, frameWidth = frame.shape[:2]  # 获取高度、宽度
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 [104, 117, 123], True, False)

    net.setInput(blob)  # 调用网络模型，输入图片进行人脸检测
    detections = net.forward()  # 四维： 批次，第一个表格，行数，列数

    faceBoxes = []  # faceBoxes存储检测到的人脸
    xx = detections.shape[2]
    for i in range(detections.shape[2]):
        # confidence中每一行保存了7个数据，第3个数据表示置信度，第4，5，6，7分别表示人脸归一化后的坐标位置
        confidence = detections[0, 0, i, 2]

        if confidence > 0.7:  # 筛选一下，将置信度大于0.7侧保留，其余不要了
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            faceBoxes.append([x1, y1, x2, y2])  # 人脸框的坐标
            # 绘制人脸框
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (0, 255, 0), int(round(frameHeight / 150)), 6)
            # 返回绘制了人脸框的帧frame、人脸包围框faceBoxes
    return frame, faceBoxes
def MAR(shape): # 计算嘴的宽高比
    # x=shape[50]
    # y=shape[50].reshape(1, 2)
    A = euclidean_distances(shape[50].reshape(1, 2),shape[58].reshape(1, 2))
    B = euclidean_distances(shape[51].reshape(1, 2),shape[57].reshape(1, 2))
    C = euclidean_distances(shape[52].reshape(1, 2),shape[56].reshape(1, 2))
    D = euclidean_distances(shape[48].reshape(1, 2),shape[54].reshape(1, 2))
    return ((A+B+C)/3)/D
def MJR(shape): #计算嘴宽度、脸颊宽度的比值
    M = euclidean_distances(shape[48].reshape(1, 2), shape[54].reshape(1, 2))  #嘴宽度
    J = euclidean_distances(shape[3].reshape(1, 2), shape[13].reshape(1, 2))   #下颌的宽度
    return M/J

def eye_aspect_ratio(eye):
    # a=eye[1]
    # aa=eye[1].reshape(1,2)
    """---------计算眼睛纵横比--------------"""
    #      1    2
    # 0             3      <----这是眼睛的6个关键点
    #      5    4
    #---------------------------------------------
    A = euclidean_distances(eye[1].reshape(1,2), eye[5].reshape(1,2))
    B = euclidean_distances(eye[2].reshape(1,2), eye[4].reshape(1,2))
    C = euclidean_distances(eye[0].reshape(1,2), eye[3].reshape(1,2))
    ear = ((A + B) /2.0) / C#纵横比
    return ear

def drawEye(eye):#绘制眼框凸包
    eyeHull = cv2.convexHull(eye)
    cv2.drawContours(frame, [eyeHull], -1, (0, 255, 0), 2)

detector = dlib.get_frontal_face_detector() # 构造脸部位置检测器
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")#读取人脸关键点定位模型
def cv2AddChineseText(img, text, position, textColor=(0, 255, 0), textSize=30):
    """ 向图片中添加中文 """
    if (isinstance(img, np.ndarray)):  # 判断是否OpenCV图片类型
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # 实现array到image的转换

    draw = ImageDraw.Draw(img)  # 在img图片上创建一个绘图的对象
    # 字体的格式
    fontStyle = ImageFont.truetype("simsun.ttc", textSize, encoding="utf-8")
    draw.text(position, text, textColor, font=fontStyle)  # 绘制文本
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)  # 转换回OpenCV格式

"""打开摄像头，将每一帧画面传入神经网络中"""
cap = cv2.VideoCapture(0)  # 装载摄像头
COUNTER=0
while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)  # 镜像处理

    # 获取人脸包围框、绘制人脸包围框（可能多个）
    frame, faceBoxes = getBoxes(faceNet, frame)
    if not faceBoxes:  # 没有人脸时检测下一帧，后续循环操作不再继续。
        print("当前镜头中没有人")
        continue
    #  遍历每一个人脸包围框
    for faceBox in faceBoxes:
        # 处理frame，将其处理为符合DNN输入的格式
        x1, y1, x2, y2 = faceBox
        face = frame[y1:y2, x1:x2]

        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), mean)  # 模型输入为227*277，参考论文
        # 调用模型，预测性别
        genderNet.setInput(blob)
        genderOuts = genderNet.forward()
        gender = genderList[genderOuts[0].argmax()]
        # 调用模型，预测年龄
        ageNet.setInput(blob)
        ageOuts = ageNet.forward()
        age = ageList[ageOuts[0].argmax()]

        result = "{},{}".format(gender, age)  # 格式化文本（年龄、性别）
        frame = cv2AddChineseText(frame, result, (x1, y1 - 30))  # 输出中文性别和年龄


        shape = predictor(frame, dlib.rectangle(*faceBox))  # 获取关键点
        # shape = predictor(face)
        # shape = predictor(frame,faceBox)
        # 将关键点转换为坐标(x,y)的形式
        shape = np.array([[p.x, p.y] for p in shape.parts()])
        mar = MAR(shape)  # 计算嘴部的高宽比
        mjr = MJR(shape)  # 计算“嘴宽/脸颊宽”
        result = "正常"  # 默认是正常表情
        print("mar", mar, "\tmjr", mjr)  # 测试一下实际值，可以根据该值确定
        if mar > 0.5:  # 可更具项目要求调整阈值。
            result = "大笑"
        elif mjr > 0.45:  # 超过阈值为微笑
            result = "微笑"
        mouthHull = cv2.convexHull(shape[48:61])  # 嘴型构造凸包
        frame = cv2AddChineseText(frame, result, mouthHull[0, 0],textColor=(255,0,255))  # 多人脸
        cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)

        rightEye = shape[36:42]  # 右眼，关键点索引从36到41（不包含42）
        leftEye = shape[42:48]  # 左眼，关键点索引从42到47（不包含48）
        rightEAR = eye_aspect_ratio(rightEye)  # 计算右眼纵横比
        leftEAR = eye_aspect_ratio(leftEye)  # 计算左眼纵横比
        ear = (leftEAR + rightEAR) / 2.0  # 均值处理

        if ear < 0.3:  # 小于0.3认为闭眼，也可能是眨眼
            COUNTER += 1  # 每检测到一次，将+1
            if COUNTER >= 50:  # 持续50帧都闭眼，则警报
                frame = cv2AddChineseText(frame, "!!!!危险!!!!", (250, 250),textColor=(255,0,0),textSize=60)
        # 宽高比>0.3，则计数器清零、解除疲劳标志
        else:
            COUNTER = 0  # 闭眼次数清零
        drawEye(leftEye)  # 绘制左眼凸包
        drawEye(rightEye)  # 绘制右眼凸包
        info = "EAR: {:.2f}".format(ear[0][0])
        frame = cv2AddChineseText(frame, info, (0, 30),textColor=(255,0,255))  # 显示眼睛闭合程度值


        cv2.imshow("result", frame)
    if cv2.waitKey(1) == 27:  # 按下Esc键，退出程序
        break
cv2.destroyAllWindows()
cap.release()


































# 作业：同时实现年龄性别检测+表情识别+疲劳检测



