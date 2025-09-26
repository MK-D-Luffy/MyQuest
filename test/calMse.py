from PIL import Image
import numpy as np

def calculate_mse(image_path1, image_path2):
    # 打开图片
    img1 = Image.open(image_path1).convert('RGB')
    img2 = Image.open(image_path2).convert('RGB')

    # 转换为numpy数组
    arr1 = np.array(img1, dtype=np.float32)
    arr2 = np.array(img2, dtype=np.float32)

    # 检查大小是否一致
    if arr1.shape != arr2.shape:
        raise ValueError("图片尺寸不一致：{} vs {}".format(arr1.shape, arr2.shape))

    # 计算均方误差
    mse = np.mean((arr1 - arr2) ** 2)
    return mse

# 示例路径
img_path1 = 'test/output_images/frame_48.png'
img_path2 = 'test/output_images/frame_49.png'  # 你可以换成任意另一张图片

mse_value = calculate_mse(img_path1, img_path2)
print(f'MSE: {mse_value:.4f}')
