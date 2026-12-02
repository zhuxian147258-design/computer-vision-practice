import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np
# =====模型初始化========
# 模型(网络模型/预训练模型):face/age/gender(脸、年龄、性别)
faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"
ageProto = "deploy_age.prototxt"
ageModel = "age_net.caffemodel"
genderProto = "deploy_gender.prototxt"
genderModel = "gender_net.caffemodel"
# 加载网络
ageNet = cv2.dnn.readNet(ageModel, ageProto)  #模型的权重参数、模型的配置。年龄
genderNet = cv2.dnn.readNet(genderModel, genderProto)  #性别
faceNet = cv2.dnn.readNet(faceModel, faceProto)  # 人脸
# ============变量初始化============== 
# 年龄段和性别
ageList = ['0-2岁', '4-6岁', '8-12岁', '15-20岁', '25-32岁', '38-43岁', '48-53岁', '60-100岁']
genderList = ['男性', '女性']
mean = (78.4263377603, 87.7689143744, 114.895847746)   #模型均值
# ========自定义函数，获取人脸包围框===============
def getBoxes(net, frame):
    frameHeight, frameWidth = frame.shape[:2]  # 获取高度、宽度

    # blobFromImage对图片进行预处理，将图像（帧）处理为DNN可以接收的格式
    # blob = blobFromImage(image, scalefactor=None, size=None, mean=None, swapRB=None, crop=None)
    # image： 输入神经网络进行处理或者分类的图片。
    # scalefactor：图片缩放尺寸。如果希望减去平均像素之后的值，全部缩小一半，那么可以将scalefactor设为1 / 2。
    # size：是神经网络在训练的时候要求输入的图片尺寸。
    # mean：需要将图片整体减去的平均值，如果我们需要对RGB图片的三个通道分别减去不同的值，那么可以使用3组平均值，如果只使用一组，那么就默认对三个通道减去一样的值。
    # 减去平均值（mean）：为了消除同一场景下不同光照的图片对最终的分类或者神经网络的影响，我们常常对图片的R、G、B 通道的像素求一个平均值，然后将每个像素值减去我们的平均值，这样就可以得到像素之间的相对值，就可以排除光照的影响。
    # swapRB：OpenCV中认为我们的图片通道顺序是BGR，但是我平均值假设的顺序是RGB，所以如果需要交换R和G，那么就要使swapRB = true
    # crop, 如果crop裁剪为真，则调整输入图像的大小，使调整大小后的一侧等于相应的尺寸，另一侧等于或大于。然后，从中心进行裁剪。如果“裁剪”为“假”，则直接调整大小而不进行裁剪并保留纵横比。
    #返回值blob：是输入图像进行随意从中心裁剪，减均值、缩放和通道交换的结果。cv2.dnn.blobFromImages和cv2.dnn.blobFromImage不同在于，前者接受多张图像，后者接受一张图像。多张图像使用cv2.dnn.blobFromImages有更少的函数调用开销，你将能够更快批处理图像或帧。
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), 
                                 [104, 117, 123], True, False)

    net.setInput(blob)# 调用网络模型，输入图片进行人脸检测
    detections = net.forward()    # 四维： 批次，第一个表格，行数，列数

    faceBoxes = []  # faceBoxes存储检测到的人脸
    xx=detections.shape[2]
    for i in range(detections.shape[2]):
        # confidence中每一行保存了7个数据，第3个数据表示置信度，第4，5，6，7分别表示人脸归一化后的坐标位置
        confidence = detections[0, 0, i, 2]

        if confidence > 0.7:  #筛选一下，将置信度大于0.7侧保留，其余不要了            
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            faceBoxes.append([x1, y1, x2, y2])  # 人脸框的坐标
            # 绘制人脸框
            cv2.rectangle(frame, (x1, y1), (x2, y2), 
                          (0, 255, 0), int(round(frameHeight / 150)),6)  
    # 返回绘制了人脸框的帧frame、人脸包围框faceBoxes
    return frame, faceBoxes

def cv2AddChineseText(img, text, position, textColor=(0, 255, 0), textSize=30):
    """ 向图片中添加中文 """
    if (isinstance(img, np.ndarray)):  # 判断是否OpenCV图片类型
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))#实现array到image的转换

    draw = ImageDraw.Draw(img)# 在img图片上创建一个绘图的对象
    # 字体的格式
    fontStyle = ImageFont.truetype("simsun.ttc", textSize, encoding="utf-8")
    draw.text(position, text, textColor, font=fontStyle) # 绘制文本
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)# 转换回OpenCV格式

"""打开摄像头，将每一帧画面传入神经网络中"""
cap = cv2.VideoCapture(0)   #装载摄像头
while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1) #镜像处理

    # 获取人脸包围框、绘制人脸包围框（可能多个）
    frame, faceBoxes = getBoxes(faceNet, frame)
    if not faceBoxes:  #没有人脸时检测下一帧，后续循环操作不再继续。
        print("当前镜头中没有人")
        continue
    #  遍历每一个人脸包围框
    for faceBox in faceBoxes:
        # 处理frame，将其处理为符合DNN输入的格式
        x1,y1,x2,y2=faceBox
        face=frame[y1:y2,x1:x2]
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227),mean)#模型输入为227*277，参考论文
        # 调用模型，预测性别
        genderNet.setInput(blob)   
        genderOuts = genderNet.forward()   
        gender = genderList[genderOuts[0].argmax()]   
        # 调用模型，预测年龄
        ageNet.setInput(blob)
        ageOuts = ageNet.forward()
        age = ageList[ageOuts[0].argmax()]

        result = "{},{}".format(gender, age)# 格式化文本（年龄、性别）
        frame = cv2AddChineseText(frame, result, (x1, y1-30))  #输出中文性别和年龄
        cv2.imshow("result", frame)
        # cv2.imshow("face", face)

    if cv2.waitKey(1) == 27:# 按下Esc键，退出程序
        break
cv2.destroyAllWindows() 
cap.release()
 