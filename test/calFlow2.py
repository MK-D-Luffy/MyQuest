import cv2
import numpy as np

# 读取两帧图像
prev_frame = cv2.imread('test/output_images/frame_1.png')
next_frame = cv2.imread('test/output_images/frame_2.png')

# 转为灰度
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

# 计算光流
flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray,
                                    None, 0.5, 3, 15, 3, 5, 1.2, 0)

# 创建一张和原图一样的图用于绘制
overlay = next_frame.copy()

# 设置步长（太密太花，建议用 16 或 10）
step = 10
h, w = next_gray.shape
for y in range(0, h, step):
    for x in range(0, w, step):
        dx, dy = flow[y, x]
        end_point = (int(x + dx), int(y + dy))
        cv2.arrowedLine(overlay, (x, y), end_point, (0, 255, 0), 1, tipLength=0.3)

# 保存叠加结果
cv2.imwrite('./optical_flow_overlay.png', overlay)
