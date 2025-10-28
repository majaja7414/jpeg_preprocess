import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from sklearn.mixture import GaussianMixture
# cv2.ximgproc 需要 opencv-contrib-python
from cv2.ximgproc import guidedFilter 

# --- 1. 色彩轉換網路 (Color Transformation Network) ---

class UNet(nn.Module):
    """
    根據論文 Table 1 實作的 U-Net 架構 [cite: 219]。
    此架構較為特殊，它接收一個6通道的輸入 (原始+色彩簡化) [cite: 219]，
    但在最後的上採樣階段，它會與 "原始的3通道" 輸入進行拼接 [cite: 219]。
    """
    def __init__(self):
        super(UNet, self).__init__()
        
        # 輔助函式 (Conv, ReLU, BN)
        def conv_block(in_c, out_c, kernel_size=3, stride=1, padding=1):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_c)
            )

        def deconv_block(in_c, out_c, kernel_size=3, stride=1, padding=1):
            return nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_c)
            )

        # Encoder (Down-sampling)
        # Input: H x W x 6
        self.conv1_1 = conv_block(6, 32)
        self.conv1_2 = conv_block(32, 32)
        self.pool1 = nn.MaxPool2d(2, 2) # H/2 x W/2 x 32 (Conv-1 output [cite: 219])
        
        self.conv2_1 = conv_block(32, 64)
        self.conv2_2 = conv_block(64, 64)
        self.pool2 = nn.MaxPool2d(2, 2) # H/4 x W/4 x 64 (Conv-2 output [cite: 219])
        
        self.conv3_1 = conv_block(64, 128)
        self.conv3_2 = conv_block(128, 128)
        self.pool3 = nn.MaxPool2d(2, 2) # H/8 x W/8 x 128
        
        # Bottleneck
        self.conv4_1 = conv_block(128, 256)
        self.conv4_2 = conv_block(256, 256)
        
        # Decoder (Up-sampling)
        # 論文的 Table 1 似乎省略了 bottleneck 和一些層，
        # 我們將遵循 U-Net 的標準 skip connection 模式並匹配 Table 1 中提到的關鍵層
        
        # Upsample 1 (Deconv-1 in Table 1)
        self.upconv1 = nn.ConvTranspose2d(256, 128, 2, 2) # H/4 x W/4 x 128
        self.dconv1_1 = conv_block(128 + 64, 128) # Concat(Deconv-1, Conv-2) [cite: 219]
        self.dconv1_2 = conv_block(128, 64) # H/4 x W/4 x 64

        # Upsample 2 (Deconv-2 in Table 1)
        self.upconv2 = nn.ConvTranspose2d(64, 64, 2, 2) # H/2 x W/2 x 64
        self.dconv2_1 = conv_block(64 + 32, 64) # Concat(Deconv-2, Conv-1) [cite: 219]
        self.dconv2_2 = conv_block(64, 32) # H/2 x W/2 x 32
        
        # Upsample 3 (Deconv-3 in Table 1)
        self.upconv3 = nn.ConvTranspose2d(32, 32, 2, 2) # H x W x 32
        # Concat(Deconv-3, Input image) [cite: 219] - Input image 是 3 通道
        self.dconv3_1 = conv_block(32 + 3, 35) # H x W x 35 [cite: 219]
        self.dconv3_2 = conv_block(35, 6) # H x W x 6 [cite: 219]
        
        # Output Layer
        self.output = nn.Conv2d(6, 3, 3, 1, 1) # H x W x 3 [cite: 219]
        self.tanh = nn.Tanh() # [cite: 219]

    def forward(self, x_6channel, x_3channel):
        """
        x_6channel: 原始圖像和色彩簡化圖像的拼接 (B, 6, H, W)
        x_3channel: 原始圖像 (B, 3, H, W)
        """
        # Encoder
        c1 = self.conv1_2(self.conv1_1(x_6channel))
        p1 = self.pool1(c1)
        
        c2 = self.conv2_2(self.conv2_1(p1))
        p2 = self.pool2(c2)
        
        c3 = self.conv3_2(self.conv3_1(p2))
        p3 = self.pool3(c3)
        
        # Bottleneck
        b = self.conv4_2(self.conv4_1(p3))
        
        # Decoder
        u1 = self.upconv1(b)
        d1 = self.dconv1_2(self.dconv1_1(torch.cat([u1, c2], dim=1)))
        
        u2 = self.upconv2(d1)
        d2 = self.dconv2_2(self.dconv2_1(torch.cat([u2, c1], dim=1)))
        
        u3 = self.upconv3(d2)
        # 執行 Table 1 [cite: 219] 中最後的特殊拼接
        d3 = self.dconv3_2(self.dconv3_1(torch.cat([u3, x_3channel], dim=1))) 
        
        out = self.tanh(self.output(d3)) # 輸出 Color residual [cite: 212]
        return out


def get_color_reduced_image(image_np, n_colors=4):
    """
    使用 GMM 進行色彩選擇 [cite: 203]。
    論文建議 N=4, 8, 16 [cite: 274]。N=4 在 BRISQUE 和 LPIPS 上表現最好 [cite: 290]。
    image_np: (H, W, 3) 範圍 [0, 255] 的 NumPy 圖像
    """
    h, w, c = image_np.shape
    pixels = image_np.reshape(-1, c)
    
    gmm = GaussianMixture(n_components=n_colors, random_state=0).fit(pixels)
    cluster_centers = gmm.means_
    labels = gmm.predict(pixels)
    
    # 用 GMM 的中心顏色替換原像素
    color_reduced_pixels = cluster_centers[labels]
    color_reduced_image = color_reduced_pixels.reshape(h, w, c).astype(np.uint8)
    
    return color_reduced_image

def apply_color_transformation(image_np, unet_model, n_colors=4, device='cuda'):
    """
    應用完整的色彩轉換網路 (圖 8) [cite: 216]。
    image_np: (H, W, 3) 範圍 [0, 255] 的 NumPy 圖像
    unet_model: 預先訓練好的 U-Net 模型
    """
    
    # 1. 色彩選擇 (GMM)
    color_reduced_np = get_color_reduced_image(image_np, n_colors) [cite: 204]
    
    # 2. 準備輸入到 U-Net
    # 將圖像標準化到 [-1, 1] (因為 U-Net 最後是 Tanh)
    original_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float().to(device) / 127.5 - 1.0
    color_reduced_tensor = torch.from_numpy(color_reduced_np.transpose(2, 0, 1)).float().to(device) / 127.5 - 1.0
    
    # 拼接為6通道
    input_6channel = torch.cat([original_tensor, color_reduced_tensor], dim=0).unsqueeze(0) # (B, 6, H, W)
    input_3channel = original_tensor.unsqueeze(0) # (B, 3, H, W)
    
    # 3. 估計色彩殘差
    unet_model.eval()
    with torch.no_grad():
        color_residual_tensor = unet_model(input_6channel, input_3channel) # [cite: 205]
    
    # 4. 產生預測圖像 (色彩簡化 + 殘差)
    predicted_tensor = color_reduced_tensor.unsqueeze(0) + color_residual_tensor # [cite: 206]
    
    # 轉換回 (H, W, 3) 範圍 [0, 255] 的 NumPy 圖像
    predicted_tensor = (predicted_tensor.squeeze(0).clamp(-1, 1) + 1.0) * 127.5
    predicted_np = predicted_tensor.cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
    
    return predicted_np


# --- 2. 偽輪廓抑制模型 (Pseudo-contour Suppression) ---

def apply_pseudo_contour_suppression(image_np):
    """
    應用偽輪廓抑制模型 (圖 9) [cite: 255]。
    image_np: (H, W, 3) 範圍 [0, 255] 的 NumPy 圖像
    """
    
    # 轉換到 YCbCr 色彩空間 [cite: 239]
    try:
        img_ycrcb = cv2.cvtColor(image_np, cv2.COLOR_RGB2YCrCb)
    except cv2.error:
        # 如果輸入是 BGR (例如 cv2.imread)，則使用 BGR2YCrCb
        img_ycrcb = cv2.cvtColor(image_np, cv2.COLOR_BGR2YCrCb)
        
    y_channel, cr_channel, cb_channel = cv2.split(img_ycrcb)
    
    # --- STEP 1: 提取低頻區域 --- [cite: 256]
    # 去噪
    y_median = cv2.medianBlur(y_channel, 5)
    
    # Canny 邊緣檢測
    edges_high_freq = cv2.Canny(y_median, threshold1=20, threshold2=30) # [cite: 257]
    
    # 閉合操作提取高頻區域 [cite: 258]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_closed = cv2.morphologyEx(edges_high_freq, cv2.MORPH_CLOSE, kernel)
    
    # 反轉得到低頻區域遮罩 [cite: 259]
    low_freq_mask = cv2.bitwise_not(edges_closed)
    
    # --- STEP 2 & 3: 標記和識別漸層區域 --- [cite: 260]
    
    # 對低頻區域進行標記 [cite: 244]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(low_freq_mask, connectivity=8)
    
    # 準備一個用於均質化的 Y 通道副本
    y_homogenized = y_channel.copy()
    
    # 在低頻區域上進行第二次 Canny 檢測 (更敏感)
    y_median_low_freq = cv2.medianBlur(y_channel, 3)
    edges_texture = cv2.Canny(y_median_low_freq, threshold1=0, threshold2=10) # [cite: 261]
    
    total_pixels = y_channel.shape[0] * y_channel.shape[1]
    
    # 遍歷所有標記的區域 (跳過背景標籤 0)
    for i in range(1, num_labels):
        region_mask = (labels == i).astype(np.uint8)
        region_pixels = stats[i, cv2.CC_STAT_AREA]
        
        # 條件 1: 區域像素必須大於總像素的 10% [cite: 263]
        if region_pixels > (0.10 * total_pixels):
            
            # 條件 2: 檢查區域內的邊緣像素比例
            edges_in_region = cv2.bitwise_and(edges_texture, edges_texture, mask=region_mask)
            edge_pixels_in_region = np.count_nonzero(edges_in_region)
            
            # 邊緣像素小於區域像素的 3% [cite: 262]
            if edge_pixels_in_region < (0.03 * region_pixels):
                # 此為漸層區域，進行均質化
                # 用該區域的平均值替換 [cite: 264]
                mean_val = cv2.mean(y_channel, mask=region_mask)[0]
                y_homogenized[region_mask == 1] = int(mean_val)
                
    # --- STEP 3 (續): 引導濾波 ---
    # 對均質化後的圖像應用引導濾波，以減少邊界處的不自然 [cite: 267]
    # 使用原始 Y 通道作為引導圖像
    y_final = guidedFilter(guide=y_channel, src=y_homogenized, radius=10, eps=0.01)
    # 轉換回 uint8
    y_final = np.clip(y_final, 0, 255).astype(np.uint8)

    # --- 合併通道並轉回 RGB ---
    final_ycrcb = cv2.merge([y_final, cr_channel, cb_channel])
    
    try:
        final_rgb = cv2.cvtColor(final_ycrcb, cv2.COLOR_YCrCb2RGB)
    except cv2.error:
        final_rgb = cv2.cvtColor(final_ycrcb, cv2.COLOR_YCrCb2BGR)
        
    return final_rgb

# --- 3. 完整的前處理流程 ---

def preprocess_image_for_jpeg(image_path, unet_model_path, n_colors=4):
    """
    對單張圖像執行完整的論文前處理。
    """
    
    # --- 載入模型和圖像 ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("[INFO] 使用f{device}進行訓練")
    
    # 載入預訓練的 U-Net 模型
    # **注意：您必須提供一個訓練好的 unet_model_path**
    try:
        unet_model = UNet().to(device)
        unet_model.load_state_dict(torch.load(unet_model_path, map_location=device))
        print(f"成功載入 U-Net 模型: {unet_model_path}")
    except FileNotFoundError:
        print(f"錯誤：找不到 U-Net 模型權重 '{unet_model_path}'。")
        print("將使用未經訓練的隨機權重模型 (僅供演示)。")
        unet_model = UNet().to(device) # 使用隨機權重
    except Exception as e:
        print(f"載入模型時發生錯誤: {e}")
        return None

    # 讀取圖像
    image_np = cv2.imread(image_path)
    if image_np is None:
        print(f"錯誤：無法讀取圖像 {image_path}")
        return None
    
    # 假設 cv2.imread 讀取的是 BGR，轉為 RGB
    image_np_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    
    # --- 步驟 1: 色彩轉換網路 ---
    print("正在應用色彩轉換網路...")
    image_after_color_net = apply_color_transformation(image_np_rgb, unet_model, n_colors, device)
    
    # --- 步驟 2: 偽輪廓抑制 ---
    print("正在應用偽輪廓抑制模型...")
    # 該函式接收 RGB，但在內部會轉換為 YCbCr
    final_preprocessed_image = apply_pseudo_contour_suppression(image_after_color_net)
    
    print("前處理完成。")
    
    # 轉回 BGR 以便 cv2.imwrite 儲存
    final_preprocessed_bgr = cv2.cvtColor(final_preprocessed_image, cv2.COLOR_RGB2BGR)
    
    return final_preprocessed_bgr

# --- 範例使用 ---

if __name__ == "__main__":
    
    # *** 您必須提供這兩個檔案路徑 ***
    INPUT_IMAGE_PATH = "path/to/your/image.png"
    UNET_MODEL_WEIGHTS_PATH = "path/to/your/unet_weights.pth" # 訓練好的模型權重
    
    OUTPUT_PREPROCESSED_PATH = "preprocessed_image.png"
    
    # 執行完整的前處理
    preprocessed_image = preprocess_image_for_jpeg(
        INPUT_IMAGE_PATH, 
        UNET_MODEL_WEIGHTS_PATH
    )
    
    if preprocessed_image is not None:
        # 儲存前處理後的圖像 (尚未壓縮)
        cv2.imwrite(OUTPUT_PREPROCESSED_PATH, preprocessed_image)
        
        # --- 接著，您可以使用您已完成的 JPEG 部分 ---
        # 例如：
        # cv2.imwrite("compressed_output.jpg", 
        #             preprocessed_image, 
        #             [cv2.IMWRITE_JPEG_QUALITY, 10]) # [cite: 281]
        
        print(f"前處理後的圖像已儲存到: {OUTPUT_PREPROCESSED_PATH}")
        print("現在您可以對此圖像進行 JPEG 壓縮。")