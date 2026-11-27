import os
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim

# 获取当前脚本路径
current_dir = os.path.dirname(os.path.abspath(__file__))


class FragileWatermarking:
    def __init__(self):
        self.block_size = 4
        self.quant_levels = 8
        self.quant_step = 256 // self.quant_levels  # 32
        self.dequant_values = np.array([self.quant_step // 2 + i * self.quant_step for i in range(self.quant_levels)],
                                       dtype=np.uint8)

    def _block_split(self, img):
        h, w = img.shape
        blocks = []
        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                blocks.append(img[i:i + self.block_size, j:j + self.block_size])
        return blocks, (h, w)

    def _block_merge(self, blocks, shape):
        h, w = shape
        img = np.zeros((h, w), dtype=np.uint8)
        idx = 0
        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                img[i:i + self.block_size, j:j + self.block_size] = blocks[idx]
                idx += 1
        return img

    def _get_mapping_index(self, idx, total_blocks):
        return (idx + total_blocks // 2) % total_blocks

    def _gram_schmidt(self, vectors):
        basis = []
        for v in vectors:
            w = v.astype(np.float64)
            for b in basis:
                w -= np.dot(v, b) * b
            norm = np.linalg.norm(w)
            if norm > 1e-10:
                w = w / norm
                basis.append(w)
            else:
                basis.append(np.zeros_like(v))
        return np.array(basis)

    def generate_auth_bits(self, block):
        block_high = (block >> 2).astype(np.float64)
        rows = [block_high[i, :] for i in range(4)]
        ortho = self._gram_schmidt(rows)
        abs_vals = np.abs(ortho).flatten()
        aa = np.mean(abs_vals)
        return (abs_vals[:4] >= aa).astype(np.uint8)

    def generate_recovery_bits(self, block):
        sub_means = np.zeros(4, dtype=np.float32)
        sub_means[0] = np.mean(block[0:2, 0:2])
        sub_means[1] = np.mean(block[0:2, 2:4])
        sub_means[2] = np.mean(block[2:4, 0:2])
        sub_means[3] = np.mean(block[2:4, 2:4])
        quantized = (sub_means // self.quant_step).astype(np.uint8)
        quantized = np.clip(quantized, 0, self.quant_levels - 1)
        val = (quantized[0] << 9) | (quantized[1] << 6) | (quantized[2] << 3) | quantized[3]
        return np.array([(val >> i) & 1 for i in range(11, -1, -1)], dtype=np.uint8)

    def embed_auth_bits(self, block, auth_bits):
        block_flat = block.flatten().copy()
        for i in range(4):
            block_flat[i] = (block_flat[i] & 0xFE) | auth_bits[i]
        return block_flat.reshape(4, 4).astype(np.uint8)

    def embed_recovery_bits(self, block, recovery_bits):
        block_flat = block.flatten().copy()
        for i in range(12):
            block_flat[4 + i] = (block_flat[4 + i] & 0xFE) | recovery_bits[i]
        return block_flat.reshape(4, 4).astype(np.uint8)

    def embed(self, img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w, c = img.shape
        h_new = (h // self.block_size) * self.block_size
        w_new = (w // self.block_size) * self.block_size
        if h != h_new or w != w_new:
            img = cv2.resize(img, (w_new, h_new))

        watermarked = np.zeros_like(img)

        for ch in range(c):
            channel = img[:, :, ch]
            blocks, shape = self._block_split(channel)
            total_blocks = len(blocks)
            recovery_bits_list = [self.generate_recovery_bits(block) for block in blocks]

            watermarked_blocks = []
            for idx, block in enumerate(blocks):
                auth_bits = self.generate_auth_bits(block)
                block_auth = self.embed_auth_bits(block, auth_bits)
                watermarked_blocks.append(block_auth)

            for idx in range(total_blocks):
                map_idx = self._get_mapping_index(idx, total_blocks)
                map_block = watermarked_blocks[map_idx]
                rec_bits = recovery_bits_list[idx]
                watermarked_blocks[map_idx] = self.embed_recovery_bits(map_block, rec_bits)

            watermarked[:, :, ch] = self._block_merge(watermarked_blocks, shape)
        return watermarked


if __name__ == '__main__':
    # 读取原始图像 (确保 lena.png 在同目录下)
    img_path = os.path.join(current_dir, 'lena.png')
    img = cv2.imread(img_path)
    if img is None:
        print("❌ 无法读取 lena.png，请检查路径！")
        exit()

    # 嵌入水印
    fw = FragileWatermarking()
    watermarked_img = fw.embed(img)

    # ================== 计算不可见性指标 ==================
    # 1. 计算 MSE
    mse = np.mean((img.astype(np.float64) - watermarked_img.astype(np.float64)) ** 2)

    # 2. 计算 PSNR (峰值信噪比)
    psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')

    # 3. 计算 SSIM (结构相似性)
    # 注意：对于彩色图像，win_size 通常设为 7 或 11，这里用 7
    ssim_val = ssim(img, watermarked_img, multichannel=True, data_range=255, win_size=7)

    print("\n========== 水印嵌入阶段不可见性评价 ==========")
    print(f"原始图像尺寸: {img.shape}")
    print(f"含水印图像 PSNR: {psnr:.2f} dB")
    print(f"含水印图像 SSIM: {ssim_val:.4f}")
    print("==============================================")

    # 保存对比图供查看
    cv2.imwrite(os.path.join(current_dir, 'original.png'), img)
    cv2.imwrite(os.path.join(current_dir, 'watermarked.png'), watermarked_img)
    print("✅ 对比图已保存为 original.png 和 watermarked.png，可自行肉眼对比。")