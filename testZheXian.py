import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt

print("当前Python解释器路径:", sys.executable)

# 切换到用户主目录
os.chdir(os.path.expanduser("~"))

from scipy.fftpack import dct, idct
from skimage.metrics import structural_similarity as ssim


class FragileWatermarking:
    def __init__(self, alpha=0.02, delta=2):
        self.alpha = alpha
        self.delta = delta
        self.block_size = 4
        self.quant_levels = 8
        self.quant_step = 256 // self.quant_levels
        self.dequant_values = np.array([self.quant_step//2 + i*self.quant_step for i in range(self.quant_levels)], dtype=np.uint8)
        self.guided_r = 1
        self.guided_eps = 1

    # ---------- 基础块操作（省略，与之前相同）----------
    def _block_split(self, img):
        h, w = img.shape
        blocks = []
        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                block = img[i:i+self.block_size, j:j+self.block_size]
                blocks.append(block)
        return blocks, (h, w)

    def _block_merge(self, blocks, shape):
        h, w = shape
        img = np.zeros((h, w), dtype=np.uint8)
        idx = 0
        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                img[i:i+self.block_size, j:j+self.block_size] = blocks[idx]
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
        quantized = np.clip(quantized, 0, self.quant_levels-1)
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
        large = cv2.resize(small, (4,4), cv2.INTER_LINEAR)
        return np.clip(large, 0, 255).astype(np.uint8)

    def embed_auth_bits(self, block, auth_bits):
        block_flat = block.flatten().copy()
        for i in range(4):
            block_flat[i] = (block_flat[i] & 0xFE) | auth_bits[i]
        return block_flat.reshape(4,4).astype(np.uint8)

    def embed_recovery_bits(self, block, recovery_bits):
        block_flat = block.flatten().copy()
        for i in range(12):
            block_flat[4+i] = (block_flat[4+i] & 0xFE) | recovery_bits[i]
        return block_flat.reshape(4,4).astype(np.uint8)

    def extract_auth_bits(self, block):
        block_flat = block.flatten()
        return (block_flat[:4] & 1).astype(np.uint8)

    def extract_recovery_bits(self, block):
        block_flat = block.flatten()
        return (block_flat[4:16] & 1).astype(np.uint8)

    def tamper_detection(self, watermarked_img):
        h, w, c = watermarked_img.shape
        tamper_mask = np.zeros((h, w), dtype=np.uint8)
        for ch in range(c):
            channel = watermarked_img[:, :, ch]
            blocks, _ = self._block_split(channel)
            blocks_w = w // self.block_size
            for idx, block in enumerate(blocks):
                auth_ext = self.extract_auth_bits(block)
                auth_gen = self.generate_auth_bits(block)
                if not np.array_equal(auth_ext, auth_gen):
                    i = (idx // blocks_w) * self.block_size
                    j = (idx % blocks_w) * self.block_size
                    tamper_mask[i:i+self.block_size, j:j+self.block_size] = 255
        return tamper_mask

    def dual_recovery(self, watermarked_img, tamper_mask):
        h, w, c = watermarked_img.shape
        recovered = watermarked_img.copy()
        blocks_w = w // self.block_size
        blocks_h = h // self.block_size
        total_blocks = blocks_h * blocks_w
        for ch in range(c):
            channel = watermarked_img[:, :, ch]
            blocks, _ = self._block_split(channel)
            tampered_blocks = []
            for ti in range(blocks_h):
                for tj in range(blocks_w):
                    i, j = ti*self.block_size, tj*self.block_size
                    if np.any(tamper_mask[i:i+self.block_size, j:j+self.block_size] == 255):
                        tampered_blocks.append((ti, tj))
            for ti, tj in tampered_blocks:
                idx = ti*blocks_w + tj
                map_idx = self._get_mapping_index(idx, total_blocks)
                mi, mj = divmod(map_idx, blocks_w)
                mi0, mj0 = mi*self.block_size, mj*self.block_size
                if not np.any(tamper_mask[mi0:mi0+self.block_size, mj0:mj0+self.block_size] == 255):
                    map_block = blocks[map_idx]
                    rec_bits = self.extract_recovery_bits(map_block)
                    val_block = self._recovery_from_bits(rec_bits)
                    recovered[ti*self.block_size:ti*self.block_size+self.block_size,
                              tj*self.block_size:tj*self.block_size+self.block_size, ch] = val_block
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
            rec_bits_list = [self.generate_recovery_bits(block) for block in blocks]

            watermarked_blocks = []
            for idx, block in enumerate(blocks):
                auth_bits = self.generate_auth_bits(block)
                block_auth = self.embed_auth_bits(block, auth_bits)
                watermarked_blocks.append(block_auth)

            for idx in range(total_blocks):
                map_idx = self._get_mapping_index(idx, total_blocks)
                map_block = watermarked_blocks[map_idx]
                rec_bits = rec_bits_list[idx]
                watermarked_blocks[map_idx] = self.embed_recovery_bits(map_block, rec_bits)

            watermarked[:, :, ch] = self._block_merge(watermarked_blocks, shape)
        return watermarked

    def _postprocess(self, recovered, guide_img, mask, r, eps):
        try:
            import cv2.ximgproc as ximgproc
            filtered = ximgproc.guidedFilter(guide_img, recovered, radius=r, eps=eps)
            mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
            result = recovered * (1 - mask3) + filtered * mask3
            return result.astype(np.uint8)
        except ImportError:
            inpaint_mask = mask.astype(np.uint8)
            return cv2.inpaint(recovered, inpaint_mask, 3, cv2.INPAINT_NS)

    def extract_and_verify(self, watermarked_img, r, eps):
        tamper_mask = self.tamper_detection(watermarked_img)
        recovered = self.dual_recovery(watermarked_img, tamper_mask)
        if np.any(tamper_mask == 255):
            recovered = self._postprocess(recovered, watermarked_img, tamper_mask, r, eps)
        return tamper_mask, recovered


# ================== 主程序 ==================
if __name__ == '__main__':
    # 固定随机种子，保持一致性（但篡改区域固定为中心，无需随机种子）
    random.seed(42)
    np.random.seed(42)

    # 读取图像
    img_path = r'/\lena.png'
    img = cv2.imread(img_path)
    if img is None:
        print(f"请提供图像文件 lena.png (路径：{img_path})")
        exit()

    fw = FragileWatermarking()
    watermarked = fw.embed(img)

    # 固定篡改区域：图像中心 64x64 正方形
    h, w, _ = watermarked.shape
    tamper_size = 64
    if h < tamper_size or w < tamper_size:
        print("图像尺寸小于64x64，请使用更大的图像")
        exit()
    top = (h - tamper_size) // 2
    left = (w - tamper_size) // 2
    bottom = top + tamper_size
    right = left + tamper_size

    tampered = watermarked.copy()
    tampered[top:bottom, left:right, :] = np.random.randint(0, 256, (tamper_size, tamper_size, 3), dtype=np.uint8)
    print(f"固定篡改区域: 中心 {tamper_size}x{tamper_size}，位置 ({top},{left}) 至 ({bottom},{right})")

    # ========== 实验一：固定 eps=1，改变半径 r ==========
    r_values = [1, 2, 3, 5, 10, 20, 50, 100]
    fixed_eps = 1
    mse_r, psnr_r, ssim_r = [], [], []

    print("\n===== 实验一：固定 eps=1，改变半径 r =====")
    for r in r_values:
        print(f"测试 r = {r} ...")
        mask, recovered = fw.extract_and_verify(tampered, r=r, eps=fixed_eps)
        orig = watermarked
        mse = np.mean((orig.astype(np.float64) - recovered.astype(np.float64))**2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
        ssim_val = ssim(orig, recovered, channel_axis=-1, data_range=255, win_size=3)
        mse_r.append(mse)
        psnr_r.append(psnr)
        ssim_r.append(ssim_val)
        print(f"  MSE={mse:.4f}, PSNR={psnr:.2f} dB, SSIM={ssim_val:.4f}")

    # 打印表格
    print("\n半径 r\tMSE\t\tPSNR (dB)\tSSIM")
    for r, m, p, s in zip(r_values, mse_r, psnr_r, ssim_r):
        print(f"{r}\t{m:.4f}\t{p:.2f}\t{s:.4f}")

    # 绘制折线图：MSE, PSNR, SSIM vs r
    fig1, axes = plt.subplots(3, 1, figsize=(10, 8))
    axes[0].plot(r_values, mse_r, 'b-o')
    axes[0].set_ylabel('MSE')
    axes[0].set_xscale('log')
    axes[0].grid(True)
    axes[1].plot(r_values, psnr_r, 'r-o')
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].set_xscale('log')
    axes[1].grid(True)
    axes[2].plot(r_values, ssim_r, 'g-o')
    axes[2].set_ylabel('SSIM')
    axes[2].set_xlabel(' r (eps=1)')
    axes[2].set_xscale('log')
    axes[2].grid(True)
    plt.tight_layout()
    plt.savefig('metrics_vs_r.png', dpi=150)
    print("\n图1已保存为 metrics_vs_r.png")

    # ========== 实验二：固定 r=1，改变 eps ==========
    eps_values = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
    fixed_r = 1
    mse_eps, psnr_eps, ssim_eps = [], [], []

    print("\n===== 实验二：固定 r=1，改变 eps =====")
    for eps in eps_values:
        print(f"测试 eps = {eps} ...")
        mask, recovered = fw.extract_and_verify(tampered, r=fixed_r, eps=eps)
        orig = watermarked
        mse = np.mean((orig.astype(np.float64) - recovered.astype(np.float64))**2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
        ssim_val = ssim(orig, recovered, channel_axis=-1, data_range=255, win_size=3)
        mse_eps.append(mse)
        psnr_eps.append(psnr)
        ssim_eps.append(ssim_val)
        print(f"  MSE={mse:.4f}, PSNR={psnr:.2f} dB, SSIM={ssim_val:.4f}")

    # 打印表格
    print("\neps\t\tMSE\t\tPSNR (dB)\tSSIM")
    for eps, m, p, s in zip(eps_values, mse_eps, psnr_eps, ssim_eps):
        print(f"{eps}\t{m:.4f}\t{p:.2f}\t{s:.4f}")

    # 绘制折线图
    fig2, axes = plt.subplots(3, 1, figsize=(10, 8))
    axes[0].semilogx(eps_values, mse_eps, 'b-o')
    axes[0].set_ylabel('MSE')
    axes[0].grid(True)
    axes[1].semilogx(eps_values, psnr_eps, 'r-o')
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].grid(True)
    axes[2].semilogx(eps_values, ssim_eps, 'g-o')
    axes[2].set_ylabel('SSIM')
    axes[2].set_xlabel(' ε ( r=1)')
    axes[2].grid(True)
    plt.tight_layout()
    plt.savefig('metrics_vs_eps.png', dpi=150)
    print("\n图2已保存为 metrics_vs_eps.png")

    plt.show()