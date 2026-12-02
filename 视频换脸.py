import cv2
import dlib
import numpy as np

JAW_POINTS = list(range(0, 17))
RIGHT_BROW_POINTS = list(range(17, 22))
LEFT_BROW_POINTS = list(range(22, 27))
NOSE_POINTS = list(range(27, 35))
RIGHT_EYE_POINTS = list(range(36, 42))
LEFT_EYE_POINTS = list(range(42, 48))
MOUTH_POINTS = list(range(48, 61))
FACE_POINTS = list(range(17, 68))
# 关键点集
POINTS = [LEFT_BROW_POINTS + RIGHT_EYE_POINTS +
          LEFT_EYE_POINTS +RIGHT_BROW_POINTS + NOSE_POINTS + MOUTH_POINTS]
# 处理为元组，后续使用方便
POINTStuple=tuple(POINTS)
def getFaceMask(im, keyPoints):#根据关键点获取脸部掩膜
    im = np.zeros(im.shape[:2], dtype=np.float64)
    for p in POINTS:
        points = cv2.convexHull(keyPoints[p])   #获取凸包
        cv2.fillConvexPoly(im, points, color=1)  #填充凸包，数字在0~1之间
        # cv2.drawContours(im,[points],-1,1,-1)
    # 单通道im构成3通道im（3，行，列），改变形状（行、列、3）适应OpenCV
    im = np.array([im, im, im]).transpose((1, 2, 0))
    im = cv2.GaussianBlur(im,(25,25), 0)#这个参数比较重要，需要调整  ！！！！！！！！！！！！！！
    return im

"""求出b脸仿射变换到a脸的变换矩阵M,此处用到的算法难以理解，大家可直接跳过"""
def getM(points1, points2):
    points1 = points1.astype(np.float64) #int8转换为浮点数类型
    points2 = points2.astype(np.float64) #转换为浮点数类型

    c1 = np.mean(points1, axis=0)   #归一化：(数值-均值)/标准差
    c2 = np.mean(points2, axis=0)   #归一化：(数值-均值)/标准差，均值不同，主要是脸五官位置大小不同
    points1 -= c1   # 减去均值
    points2 -= c2   # 减去均值
    s1 = np.std(points1)    # 方差计算标准差
    s2 = np.std(points2)    # 方差计算标准差

    points1 /= s1   # 除标准差,计算出归一化的结果
    points2 /= s2   # 除标准差,计算出归一化的结果

    # 奇异值分解，Singular Value Decomposition
    U, S, Vt = np.linalg.svd(points1.T * points2)
    R = (U * Vt).T# 通过U和Vt找到R
    return np.hstack(((s2/s1)*R, c2.T-(s2/s1)*R*c1.T))

def getKeyPoints(im):#获取关键点
    rects = detector(im, 1) #获取人脸方框位置
    shape = predictor(im, rects[0])  # 获取关键点
    s= np.matrix([[p.x, p.y] for p in shape.parts()])
    return s

detector = dlib.get_frontal_face_detector() #构造脸部位置检测器
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")#读取人脸关键点定位模型
"""修改b图的颜色值，与a图相同"""
def normalColor(a, b):
    ksize=(111,111)   #非常大的核，去噪等运算时为11就比较大了    # ！！！！！！！！！！！！
    aGauss = cv2.GaussianBlur(a, ksize, 0)  #对a进行高斯滤波
    bGauss = cv2.GaussianBlur(b, ksize, 0)  #对b进行高斯滤波
    weight= aGauss/ bGauss  # 计算目标图像调整颜色的权重值,存在0除警告，可忽略。
    where_are_inf = np.isinf(weight)
    weight[where_are_inf] = 0
    return b * weight

a=cv2.imread("image3.jpg")    #换脸A图片
b=cv2.imread("teacherli.jpg")   #换脸B图片
def huan(a,b):
    aKeyPoints = getKeyPoints(a)    #获取A图片的68关键点
    bKeyPoints = getKeyPoints(b)    #获取B图片的68关键点
    aMask = getFaceMask(a, aKeyPoints)#获取图片A的人脸掩膜
    bMask = getFaceMask(b, bKeyPoints)#获取图片B的人脸掩膜
    """求出b脸仿射变换到a脸的变换矩阵M"""
    M = getM(aKeyPoints[POINTStuple],bKeyPoints[POINTStuple])
    """将b的脸部（bmask）根据M仿射变换到a上"""
    dsize=a.shape[:2][::-1]
    bMaskWarp=cv2.warpAffine(bMask, M, dsize,
                       borderMode=cv2.BORDER_TRANSPARENT,
                       flags=cv2.WARP_INVERSE_MAP)
    """获取脸部最大值（两个脸模板叠加）"""
    mask = np.max([aMask, bMaskWarp],axis=0)
    """ 使用仿射矩阵M，将b映射到a """
    bWrap =cv2.warpAffine(b, M, dsize,
                       borderMode=cv2.BORDER_TRANSPARENT,
                       flags=cv2.WARP_INVERSE_MAP)
    #求b图片的仿射到图片a的颜色值，b的颜色值改为a的颜色
    bcolor = normalColor(a, bWrap)
    # ===========step8: 换脸（mask区域用bcolor，非mask区域用a）=============
    out = a * (1.0 - mask) + bcolor * mask
    return out/255

cap=cv2.VideoCapture(0)
while 1:
    _,frame=cap.read()
    res=huan(frame,b)
    cv2.imshow('',res)
    if cv2.waitKey(1)==27:
        break


