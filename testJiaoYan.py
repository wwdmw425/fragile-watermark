import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt

print("当前Python解释器路径:", sys.executable)

from scipy.fftpack import dct, idct
from skimage.metrics import structural_similarity as ssim
import pywt
import torch


class FragileWatermarking:
    # 类定义保持不变（与您的 testJiaoYan.py 完全相同，为了节省篇幅此处不重复）
    # 实际使用时请将您原有的 FragileWatermarking 类完整粘贴在此处
    # 以下省略类定义，您需要将上面的类定义复制到这里
    def __init__(self, alpha=0.02, delta=2):
        self.alpha = alpha
        self.delta = delta
        self.block_size = 4
        self.quant_levels = 8
        self.quant_step = 256 // self.quant_levels
        self.dequant_values = np.array([self.quant_step // 2 + i * self.quant_step for i in range(self.quant_levels)],
                                       dtype=np.uint8)

    # ------------------ 基础块操作 ------------------
    def _block_split(self, img):
        h, w = img.shape
        blocks = []
        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                block = img[i:i + self.block_size, j:j + self.block_size]
                blocks.append(block)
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
        offset = total_blocks // 2
        return (idx + offset) % total_blocks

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
        bits = (abs_vals[:4] >= aa).astype(np.uint8)
        return bits

    def generate_recovery_bits(self, block):
        sub_means = np.zeros(4, dtype=np.float32)
        sub_means[0] = np.mean(block[0:2, 0:2])
        sub_means[1] = np.mean(block[0:2, 2:4])
        sub_means[2] = np.mean(block[2:4, 0:2])
        sub_means[3] = np.mean(block[2:4, 2:4])
        quantized = (sub_means // self.quant_step).astype(np.uint8)
        quantized = np.clip(quantized, 0, self.quant_levels - 1)
        val = (quantized[0] << 9) | (quantized[1] << 6) | (quantized[2] << 3) | quantized[3]
        bits = np.array([(val >> i) & 1 for i in range(11, -1, -1)], dtype=np.uint8)
        return bits

    def _recovery_from_bits(self, bits):
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        q0 = (val >> 9) & 0x07
        q1 = (val >> 6) & 0x07
        q2 = (val >> 3) & 0x07
        q3 = val & 0x07
        means = self.dequant_values[[q0, q1, q2, q3]].astype(np.uint8)
        small = np.array([[means[0], means[1]],
                          [means[2], means[3]]], dtype=np.uint8)
        large = cv2.resize(small, (4, 4), interpolation=cv2.INTER_LINEAR)
        large = np.clip(large, 0, 255).astype(np.uint8)
        return large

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

    def extract_auth_bits(self, block):
        block_flat = block.flatten()
        bits = (block_flat[:4] & 1).astype(np.uint8)
        return bits

    def extract_recovery_bits(self, block):
        block_flat = block.flatten()
        bits = (block_flat[4:16] & 1).astype(np.uint8)
        return bits

    # 篡改检测：中值滤波提取认证比特（核5），允许1位容差
    def tamper_detection(self, watermarked_img, auth_tol=1):
        h, w, c = watermarked_img.shape
        tamper_mask = np.zeros((h, w), dtype=np.uint8)
        for ch in range(c):
            channel = watermarked_img[:, :, ch]
            channel_denoised = cv2.medianBlur(channel, 5)
            blocks_denoised, _ = self._block_split(channel_denoised)
            blocks_orig, _ = self._block_split(channel)
            blocks_w = w // self.block_size
            for idx, block_denoised in enumerate(blocks_denoised):
                auth_ext = self.extract_auth_bits(block_denoised)
                auth_gen = self.generate_auth_bits(blocks_orig[idx])
                hamming_dist = np.sum(auth_ext != auth_gen)
                if hamming_dist > auth_tol:
                    i = (idx // blocks_w) * self.block_size
                    j = (idx % blocks_w) * self.block_size
                    tamper_mask[i:i + self.block_size, j:j + self.block_size] = 255
        return tamper_mask

    # 多轮恢复
    def multi_round_recovery(self, watermarked_img, tamper_mask, max_rounds=2):
        h, w, c = watermarked_img.shape
        recovered = watermarked_img.copy()
        blocks_w = w // self.block_size
        blocks_h = h // self.block_size
        total_blocks = blocks_h * blocks_w

        status = np.zeros((blocks_h, blocks_w), dtype=np.uint8)
        for ti in range(blocks_h):
            for tj in range(blocks_w):
                i, j = ti * self.block_size, tj * self.block_size
                if np.any(tamper_mask[i:i+self.block_size, j:j+self.block_size] == 255):
                    status[ti, tj] = 1

        for rnd in range(max_rounds):
            for ch in range(c):
                channel = watermarked_img[:, :, ch]
                blocks, _ = self._block_split(channel)
                for ti in range(blocks_h):
                    for tj in range(blocks_w):
                        if status[ti, tj] != 1:
                            continue
                        idx = ti * blocks_w + tj
                        map_idx = self._get_mapping_index(idx, total_blocks)
                        mi = map_idx // blocks_w
                        mj = map_idx % blocks_w
                        if status[mi, mj] != 1:
                            map_block = blocks[map_idx]
                            rec_bits = self.extract_recovery_bits(map_block)
                            val_block = self._recovery_from_bits(rec_bits)
                            recovered[ti*self.block_size:(ti+1)*self.block_size,
                                      tj*self.block_size:(tj+1)*self.block_size, ch] = val_block
                            status[ti, tj] = 2
            if np.sum(status == 1) == 0:
                break
        return recovered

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

    # 后处理：引导滤波 + 轻度非局部均值去噪 + 轻度中值滤波（仅篡改区域）
    def _postprocess(self, recovered, guide_img, mask):
        try:
            import cv2.ximgproc as ximgproc
            filtered = ximgproc.guidedFilter(guide_img, recovered, radius=1, eps=1)
            filtered = cv2.fastNlMeansDenoisingColored(filtered, None, h=3, hColor=5,
                                                       templateWindowSize=7, searchWindowSize=21)
            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255
            medianed = cv2.medianBlur(filtered, 3)
            result = filtered * (1 - mask_3ch) + medianed * mask_3ch
            return result.astype(np.uint8)
        except ImportError:
            inpaint_mask = mask.astype(np.uint8)
            return cv2.inpaint(recovered, inpaint_mask, 3, cv2.INPAINT_NS)

    def extract_and_verify(self, watermarked_img):
        tamper_mask = self.tamper_detection(watermarked_img, auth_tol=1)
        recovered = self.multi_round_recovery(watermarked_img, tamper_mask, max_rounds=2)
        if np.any(tamper_mask == 255):
            recovered = self._postprocess(recovered, watermarked_img, tamper_mask)
        return tamper_mask, recovered


# ================== 主程序（多噪声强度测试 + 折线图） ==================
if __name__ == '__main__':
    base_path = r'/'
    img_path = os.path.join(base_path, 'lena.png')

    # 读取原始图像
    img = cv2.imread(img_path)
    if img is None:
        print("❌ 无法读取 lena.png")
        exit()

    # 嵌入水印（只做一次，所有噪声攻击基于同一水印图像）
    fw = FragileWatermarking()
    watermarked = fw.embed(img)

    # 噪声强度列表（椒盐噪声密度）
    noise_ratios = [0.005,0.01, 0.03, 0.05, 0.07, 0.10]
    mse_list = []
    psnr_list = []
    ssim_list = []

    for ratio in noise_ratios:
        # 对水印图像添加椒盐噪声
        tampered = watermarked.copy()
        h, w, c = tampered.shape
        total_pixels = h * w * c
        num_noise = int(total_pixels * ratio)

        coords = [np.random.randint(0, i, num_noise) for i in (h, w, c)]
        for k in range(num_noise):
            x, y, ch = coords[0][k], coords[1][k], coords[2][k]
            tampered[x, y, ch] = 0 if np.random.rand() < 0.5 else 255

        print(f"\n===== 测试噪声密度: {ratio*100:.0f}% =====")

        # 检测与恢复
        mask, recovered = fw.extract_and_verify(tampered)

        # 计算质量指标（与原水印图比较）
        mse = np.mean((watermarked.astype(np.float64) - recovered.astype(np.float64)) ** 2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
        ssim_val = ssim(watermarked, recovered, channel_axis=-1, data_range=255, win_size=3)

        mse_list.append(mse)
        psnr_list.append(psnr)
        ssim_list.append(ssim_val)

        print(f"MSE: {mse:.4f}, PSNR: {psnr:.2f} dB, SSIM: {ssim_val:.4f}")

    # 打印汇总表格
    print("\n========== 汇总结果 ==========")
    print("噪声密度\tMSE\t\tPSNR (dB)\tSSIM")
    for ratio, mse, psnr, ssim_val in zip(noise_ratios, mse_list, psnr_list, ssim_list):
        print(f"{ratio*100:.0f}%\t\t{mse:.4f}\t{psnr:.2f}\t{ssim_val:.4f}")

    # 绘制折线图（PSNR vs 噪声密度）
    x_labels = [r*100 for r in noise_ratios]  # 转换为百分比
    plt.figure(figsize=(8, 5))
    plt.plot(x_labels, psnr_list, 'r-o', linewidth=2, markersize=8)
    plt.xlabel('Salt-and-Pepper Noise Density (%)', fontsize=12)
    plt.ylabel('PSNR (dB)', fontsize=12)
    plt.title('PSNR Variation with Salt-and-Pepper Noise Density', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    for x, y in zip(x_labels, psnr_list):
        plt.text(x, y+0.5, f'{y:.2f}', ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig('psnr_vs_noise_density.png', dpi=150)
    plt.show()
    print("\n折线图已保存为 psnr_vs_noise_density.png")