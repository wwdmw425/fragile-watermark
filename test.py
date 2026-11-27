import os
import numpy as np
import cv2
import pywt
import torch
import sys

print("当前Python解释器路径:", sys.executable)

# 切换到用户主目录，避免因工作目录无权限导致文件写入失败
os.chdir(os.path.expanduser("~"))

from scipy.fftpack import dct, idct
from skimage.metrics import structural_similarity as ssim


# ================== 需要安装的依赖 ==================
# pip install opencv-python numpy scipy scikit-image pywavelets torch torchvision
# 如需引导滤波：pip install opencv-contrib-python

class FragileWatermarking:
    def __init__(self, alpha=0.02, delta=2, use_subblock_quant=True, use_postprocess=True):
        self.alpha = alpha
        self.delta = delta
        self.block_size = 4
        # 2x2子块均值量化：3比特（8级）
        self.quant_levels = 8
        self.quant_step = 256 // self.quant_levels  # 32
        self.dequant_values = np.array([self.quant_step//2 + i*self.quant_step for i in range(self.quant_levels)], dtype=np.uint8)
        # 消融实验控制标志
        self.use_subblock_quant = use_subblock_quant
        self.use_postprocess = use_postprocess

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

    # ---------- 认证比特：4位 ----------
    def generate_auth_bits(self, block):
        block_high = (block >> 2).astype(np.float64)
        rows = [block_high[i, :] for i in range(4)]
        ortho = self._gram_schmidt(rows)
        abs_vals = np.abs(ortho).flatten()
        aa = np.mean(abs_vals)
        bits = (abs_vals[:4] >= aa).astype(np.uint8)  # 只取前4位
        return bits

    # ---------- 恢复比特生成（支持子块量化 / 单值均值）----------
    def generate_recovery_bits(self, block):
        if self.use_subblock_quant:
            # 原始：4个2x2子块均值 -> 各3比特 -> 12比特
            sub_means = np.zeros(4, dtype=np.float32)
            sub_means[0] = np.mean(block[0:2, 0:2])
            sub_means[1] = np.mean(block[0:2, 2:4])
            sub_means[2] = np.mean(block[2:4, 0:2])
            sub_means[3] = np.mean(block[2:4, 2:4])
            quantized = (sub_means // self.quant_step).astype(np.uint8)
            quantized = np.clip(quantized, 0, self.quant_levels-1)
            val = (quantized[0] << 9) | (quantized[1] << 6) | (quantized[2] << 3) | quantized[3]
        else:
            # 单值均值：整个4x4块均值 -> 3比特 -> 只用3位，高位补0凑12位
            mean_val = np.mean(block)
            q = int(mean_val // self.quant_step)
            q = np.clip(q, 0, self.quant_levels-1)
            val = q << 9   # 将3比特放在高3位，低9位为0，仍为12位整数
        # 转换为12位二进制数组
        bits = np.array([(val >> i) & 1 for i in range(11, -1, -1)], dtype=np.uint8)
        return bits

    # ---------- 从恢复比特重建4x4块 ----------
    def _recovery_from_bits(self, bits):
        # 拼接12比特整数
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        if self.use_subblock_quant:
            q0 = (val >> 9) & 0x07
            q1 = (val >> 6) & 0x07
            q2 = (val >> 3) & 0x07
            q3 = val & 0x07
            means = self.dequant_values[[q0, q1, q2, q3]].astype(np.uint8)
            small = np.array([[means[0], means[1]],
                              [means[2], means[3]]], dtype=np.uint8)
            large = cv2.resize(small, (4,4), interpolation=cv2.INTER_LINEAR)
        else:
            # 单值均值：只使用高3位
            q = (val >> 9) & 0x07
            mean_val = self.dequant_values[q]
            large = np.full((4,4), mean_val, dtype=np.uint8)
        return np.clip(large, 0, 255).astype(np.uint8)

    # ---------- 嵌入认证比特到前4个像素 ----------
    def embed_auth_bits(self, block, auth_bits):
        block_flat = block.flatten().copy()
        for i in range(4):  # 只修改前4个像素的LSB
            block_flat[i] = (block_flat[i] & 0xFE) | auth_bits[i]
        return block_flat.reshape(4, 4).astype(np.uint8)

    # ---------- 嵌入恢复比特到第5-16个像素 ----------
    def embed_recovery_bits(self, block, recovery_bits):
        block_flat = block.flatten().copy()
        for i in range(12):  # 12位恢复比特
            block_flat[4 + i] = (block_flat[4 + i] & 0xFE) | recovery_bits[i]
        return block_flat.reshape(4, 4).astype(np.uint8)

    # ---------- 提取认证比特 ----------
    def extract_auth_bits(self, block):
        block_flat = block.flatten()
        bits = (block_flat[:4] & 1).astype(np.uint8)
        return bits

    # ---------- 提取恢复比特 ----------
    def extract_recovery_bits(self, block):
        block_flat = block.flatten()
        bits = (block_flat[4:16] & 1).astype(np.uint8)
        return bits

    # ---------- 篡改检测 ----------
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
                    tamper_mask[i:i + self.block_size, j:j + self.block_size] = 255
        return tamper_mask

    # ---------- 第一轮恢复：利用映射块恢复（恢复为4x4块）----------
    def dual_recovery(self, watermarked_img, tamper_mask):
        h, w, c = watermarked_img.shape
        recovered = watermarked_img.copy()
        blocks_w = w // self.block_size
        blocks_h = h // self.block_size
        total_blocks = blocks_h * blocks_w
        print(f"图像尺寸: {h}x{w}, 块数: {blocks_h}x{blocks_w}")

        for ch in range(c):
            channel = watermarked_img[:, :, ch]
            blocks, _ = self._block_split(channel)
            print(f"\n处理通道 {ch}")

            tampered_blocks = []
            for ti in range(blocks_h):
                for tj in range(blocks_w):
                    i, j = ti * self.block_size, tj * self.block_size
                    if np.any(tamper_mask[i:i + self.block_size, j:j + self.block_size] == 255):
                        tampered_blocks.append((ti, tj))
            print(f"篡改块数量: {len(tampered_blocks)}")

            recovered_count1 = 0
            for ti, tj in tampered_blocks:
                idx = ti * blocks_w + tj
                map_idx = self._get_mapping_index(idx, total_blocks)
                mi = map_idx // blocks_w
                mj = map_idx % blocks_w
                mi_p, mj_p = mi * self.block_size, mj * self.block_size
                # 检查映射块是否未被篡改
                if not np.any(tamper_mask[mi_p:mi_p + self.block_size, mj_p:mj_p + self.block_size] == 255):
                    map_block = blocks[map_idx]
                    rec_bits = self.extract_recovery_bits(map_block)
                    # 重建4x4块
                    val_block = self._recovery_from_bits(rec_bits)
                    recovered[ti * self.block_size:ti * self.block_size + self.block_size,
                              tj * self.block_size:tj * self.block_size + self.block_size, ch] = val_block
                    recovered_count1 += 1
                    print(f"  块({ti},{tj}) 由映射块({mi},{mj}) 恢复")
            print(f"第一轮恢复块数: {recovered_count1}")

        return recovered

    # ---------- 嵌入水印 ----------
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

    # ---------- 后处理：引导滤波（推荐）或OpenCV修复 ----------
    def _postprocess(self, recovered, guide_img, mask):
        """
        recovered: 初步恢复的图像（含篡改区域填充）
        guide_img: 引导图像（可使用原水印图像或 recovered 自身）
        mask: 篡改区域二值掩码（白色为篡改）
        """
        try:
            import cv2.ximgproc as ximgproc
            print("引导滤波开始...")
            filtered = ximgproc.guidedFilter(guide_img, recovered, radius=1, eps=1)
            print("引导滤波完成")
            # 只将篡改区域替换为滤波结果，保留未篡改区域
            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255
            result = recovered * (1 - mask_3ch) + filtered * mask_3ch
            return result.astype(np.uint8)
        except ImportError:
            print("opencv-contrib-python未安装，使用OpenCV修复代替引导滤波")
            inpaint_mask = mask.astype(np.uint8)
            result = cv2.inpaint(recovered, inpaint_mask, 3, cv2.INPAINT_NS)
            return result

    # ---------- 提取、验证并修复（水印恢复 + 后处理）----------
    def extract_and_verify(self, watermarked_img):
        tamper_mask = self.tamper_detection(watermarked_img)
        # 第一轮恢复（基于水印）
        recovered = self.dual_recovery(watermarked_img, tamper_mask)
        # 如果有篡改区域，根据标志决定是否应用后处理平滑
        if self.use_postprocess and np.any(tamper_mask == 255):
            print("应用后处理平滑...")
            # 使用原水印图像作为引导（未篡改部分可信）
            recovered = self._postprocess(recovered, watermarked_img, tamper_mask)
            print("后处理完成。")
        return tamper_mask, recovered


# ================== 消融实验主程序 ==================
if __name__ == '__main__':
    # 固定图像路径
    img_path = r'/lena.png'
    img = cv2.imread(img_path)
    if img is None:
        print("请提供图像文件 lena.png (路径：LaMa_test_images/lena.png)")
        exit()

    # 定义三种配置
    configs = [
        {"name": "完整算法 (子块量化+引导滤波)", "subblock": True, "post": True},
        {"name": "移除子块量化 (单值均值+引导滤波)", "subblock": False, "post": True},
        {"name": "移除引导滤波 (子块量化+无后处理)", "subblock": True, "post": False},
    ]

    results = []
    for cfg in configs:
        print("\n" + "="*60)
        print(f"正在运行: {cfg['name']}")
        print("="*60)

        fw = FragileWatermarking(use_subblock_quant=cfg["subblock"], use_postprocess=cfg["post"])
        watermarked = fw.embed(img)

        # 动态计算篡改区域（中心 64x64 块）
        h, w, _ = watermarked.shape
        size = min(64, h // 4, w // 4)
        center_h, center_w = h // 2, w // 2
        top = center_h - size // 2
        left = center_w - size // 2
        bottom = top + size
        right = left + size

        tampered = watermarked.copy()
        tampered[top:bottom, left:right, :] = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)

        mask, recovered = fw.extract_and_verify(tampered)

        # 计算质量指标（与原始水印图像比较）
        original_watermarked = watermarked
        mse = np.mean((original_watermarked.astype(np.float64) - recovered.astype(np.float64)) ** 2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
        ssim_val = ssim(original_watermarked, recovered, channel_axis=-1, data_range=255, win_size=3)

        tampered_pixels = np.sum(mask == 255)
        if tampered_pixels > 0:
            orig_tampered = original_watermarked[mask == 255]
            rec_tampered = recovered[mask == 255]
            correct = np.sum(np.all(orig_tampered == rec_tampered, axis=1))
            recovery_acc = correct / tampered_pixels * 100
        else:
            recovery_acc = 100.0

        results.append({
            "config": cfg["name"],
            "MSE": mse,
            "PSNR (dB)": psnr,
            "SSIM": ssim_val,
            "Recovery Acc (%)": recovery_acc,
            "Tampered Pixels": tampered_pixels
        })

        # 可选：显示中间结果
        cv2.imshow(f'Mask - {cfg["name"]}', mask)
        cv2.imshow(f'Recovered - {cfg["name"]}', recovered)

    # 打印对比表格
    print("\n\n========== 消融实验结果对比 ==========")
    print(f"{'配置':<30} {'MSE':<12} {'PSNR(dB)':<12} {'SSIM':<10} {'恢复准确率(%)':<15}")
    for r in results:
        print(f"{r['config']:<30} {r['MSE']:<12.4f} {r['PSNR (dB)']:<12.2f} {r['SSIM']:<10.4f} {r['Recovery Acc (%)']:<15.2f}")

    cv2.waitKey(0)
    cv2.destroyAllWindows()