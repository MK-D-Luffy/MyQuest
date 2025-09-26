import cv2
import numpy as np
import os

# 设定帧路径模板
frame_dir = "./test/output_images"  # 你的帧图像所在目录
output_dir = "./optical_flow_output"
os.makedirs(output_dir, exist_ok=True)

# 光流箭头绘制函数
def draw_flow_arrows(prev, flow, step=8):
    h, w = prev.shape[:2]
    overlay = cv2.cvtColor(prev, cv2.COLOR_GRAY2BGR)

    for y in range(0, h, step):
        for x in range(0, w, step):
            fx, fy = flow[y, x]
            if np.hypot(fx, fy) > 1:
                cv2.arrowedLine(overlay, (x, y), (int(x+fx), int(y+fy)), (0, 255, 0), 1, tipLength=0.4)
    return overlay

# 主处理逻辑
for i in range(0, 49):
    prev_path = os.path.join(frame_dir, f"frame_{i}.png")
    next_path = os.path.join(frame_dir, f"frame_{i+1}.png")

    # 读取图像并转为灰度
    prev = cv2.imread(prev_path)
    next = cv2.imread(next_path)
    if prev is None or next is None:
        print(f"Missing frame {i} or {i+1}, skipping...")
        continue

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next, cv2.COLOR_BGR2GRAY)

    # 计算光流
    flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray,
                                        None, 0.5, 3, 15, 3, 5, 1.2, 0)

    # 绘制叠加箭头图
    flow_overlay = draw_flow_arrows(prev_gray, flow)

    # 保存图像
    out_path = os.path.join(output_dir, f"optical_flow_{i:03d}.png")
    cv2.imwrite(out_path, flow_overlay)

    print(f"Saved {out_path}")
