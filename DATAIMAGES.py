import os
import cv2
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

# ==========================================
# 1. CẤU HÌNH BAN ĐẦU
# ==========================================
data_dir = r"D:\Downloads\images_of_2" 
csv_filename = "data2.csv"
label = 'garlic'
IMG_SIZE = 240

X = []
y = []

print("Đang đọc và duỗi thẳng ảnh...")

# ==========================================
# 2. ĐỌC VÀ CHUẨN BỊ DỮ LIỆU
# ==========================================
for img_name in os.listdir(data_dir):
    img_path = os.path.join(data_dir, img_name)
    
    # Đọc ảnh xám để tối ưu ngay từ đầu
    img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    
    if img_array is not None:
        resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
        
        # Duỗi thẳng ảnh ngay tại đây
        X.append(resized_array.flatten())
        y.append(label)

# Chuyển sang Numpy array
X = np.array(X)
y = np.array(y)

so_luong_anh = X.shape[0]
so_pixel_goc = X.shape[1]

print(f"Dữ liệu gốc: {so_luong_anh} ảnh, mỗi ảnh có {so_pixel_goc} pixel.")

# ==========================================
# 3. ÁP DỤNG PCA
# ==========================================
print("Đang thực hiện giảm chiều dữ liệu bằng PCA...")

# LƯU Ý QUAN TRỌNG: PCA hoạt động tốt nhất khi dữ liệu đã được chuẩn hóa (scale)
# Nên ở đây chúng ta phải chia cho 255.0 để đưa về khoảng [0, 1] trước khi đưa vào PCA
X_scaled = X / 255.0

# Khởi tạo mô hình PCA giữ lại 95% phương sai (variance)
# Lưu ý: Số lượng component tạo ra tối đa không thể vượt quá số lượng ảnh bạn có
pca = PCA(n_components=0.95)

# Fit và transform dữ liệu
X_pca = pca.fit_transform(X_scaled)

so_cot_sau_pca = X_pca.shape[1]
print(f"PCA đã nén từ {so_pixel_goc} cột xuống chỉ còn {so_cot_sau_pca} cột (Giữ lại 95% thông tin).")

# ==========================================
# 4. LƯU RA CSV
# ==========================================
print(f"Đang lưu file '{csv_filename}'...")

# Lấy các cột đặc trưng sau khi PCA (thường là các số thập phân float)
df = pd.DataFrame(X_pca)

# Thêm cột nhãn
df['label'] = y

df.to_csv(csv_filename, index=False)

print("\n--- HOÀN THÀNH ---")
print(f"Kích thước file CSV siêu nhẹ (hàng, cột): {df.shape}")
