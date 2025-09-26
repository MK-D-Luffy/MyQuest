import cv2
import numpy as np

# 读取图像帧
prev_frame = cv2.imread('test/output_images/frame_1.png')
next_frame = cv2.imread('test/output_images/frame_40.png')

# 转灰度图
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

# 计算光流
flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray,
                                    None, 0.5, 3, 15, 3, 5, 1.2, 0)

# 准备 HSV 图像可视化光流
hsv = np.zeros_like(prev_frame)
hsv[..., 1] = 255

# 将光流转为角度和大小
magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
hsv[..., 0] = angle * 180 / np.pi / 2
hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

# 转为 BGR 格式以保存
flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

# 保存结果图
cv2.imwrite('./optical_flow_result.png', flow_rgb)
