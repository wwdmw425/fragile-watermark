import os
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim

current_dir = os.path.dirname(os.path.abspath(__file__))


class FragileWatermarking:
    def __init__(self, alpha=0.02, delta=2):
        self.alpha = alpha
        self.delta = delta
        self.block_size = 4
        self.quant_levels = 8
        self.quant_step = 256 // self.quant_levels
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

    def _recovery_from_bits(self, bits):
        val = 0
        for b in bits: val = (val << 1) | int(b)
        q0, q1, q2, q3 = (val >> 9) & 0x07, (val >> 6) & 0x07, (val >> 3) & 0x07, val & 0x07
        means = self.dequant_values[[q0, q1, q2, q3]].astype(np.uint8)
        small = np.array([[means[0], means[1]], [means[2], means[3]]], dtype=np.uint8)
        return np.clip(cv2.resize(small, (4, 4), interpolation=cv2.INTER_LINEAR), 0, 255).astype(np.uint8)

    def embed_auth_bits(self, block, auth_bits):
        block_flat = block.flatten().copy()
        for i in range(4): block_flat[i] = (block_flat[i] & 0xFE) | auth_bits[i]
        return block_flat.reshape(4, 4).astype(np.uint8)

    def embed_recovery_bits(self, block, recovery_bits):
        block_flat = block.flatten().copy()
        for i in range(12): block_flat[4 + i] = (block_flat[4 + i] & 0xFE) | recovery_bits[i]
        return block_flat.reshape(4, 4).astype(np.uint8)

    def extract_auth_bits(self, block):
        return (block.flatten()[:4] & 1).astype(np.uint8)

    def extract_recovery_bits(self, block):
        return (block.flatten()[4:16] & 1).astype(np.uint8)

    def tamper_detection(self, watermarked_img):
        h, w, c = watermarked_img.shape
        tamper_mask = np.zeros((h, w), dtype=np.uint8)
        for ch in range(c):
            channel = watermarked_img[:, :, ch]
            blocks, _ = self._block_split(channel)
            blocks_w = w // self.block_size
            for idx, block in enumerate(blocks):
                if not np.array_equal(self.extract_auth_bits(block), self.generate_auth_bits(block)):
                    i, j = (idx // blocks_w) * self.block_size, (idx % blocks_w) * self.block_size
                    tamper_mask[i:i + self.block_size, j:j + self.block_size] = 255
        return tamper_mask

    def dual_recovery(self, watermarked_img, tamper_mask):
        h, w, c = watermarked_img.shape
        recovered = watermarked_img.copy()
        blocks_w, blocks_h = w // self.block_size, h // self.block_size
        total_blocks = blocks_h * blocks_w
        for ch in range(c):
            blocks, _ = self._block_split(watermarked_img[:, :, ch])
            for ti in range(blocks_h):
                for tj in range(blocks_w):
                    i, j = ti * self.block_size, tj * self.block_size
                    if np.any(tamper_mask[i:i + self.block_size, j:j + self.block_size] == 255):
                        idx = ti * blocks_w + tj
                        map_idx = self._get_mapping_index(idx, total_blocks)
                        mi, mj = map_idx // blocks_w, map_idx % blocks_w
                        mi_p, mj_p = mi * self.block_size, mj * self.block_size
                        if not np.any(tamper_mask[mi_p:mi_p + self.block_size, mj_p:mj_p + self.block_size] == 255):
                            rec_bits = self.extract_recovery_bits(blocks[map_idx])
                            recovered[i:i + self.block_size, j:j + self.block_size, ch] = self._recovery_from_bits(
                                rec_bits)
        return recovered

    def embed(self, img):
        if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w, c = img.shape
        h_new, w_new = (h // self.block_size) * self.block_size, (w // self.block_size) * self.block_size
        if h != h_new or w != w_new: img = cv2.resize(img, (w_new, h_new))
        watermarked = np.zeros_like(img)
        for ch in range(c):
            blocks, shape = self._block_split(img[:, :, ch])
            total_blocks = len(blocks)
            recovery_bits_list = [self.generate_recovery_bits(block) for block in blocks]
            watermarked_blocks = [self.embed_auth_bits(block, self.generate_auth_bits(block)) for block in blocks]
            for idx in range(total_blocks):
                map_idx = self._get_mapping_index(idx, total_blocks)
                watermarked_blocks[map_idx] = self.embed_recovery_bits(watermarked_blocks[map_idx],
                                                                       recovery_bits_list[idx])
            watermarked[:, :, ch] = self._block_merge(watermarked_blocks, shape)
        return watermarked

    def extract_and_verify(self, watermarked_img):
        tamper_mask = self.tamper_detection(watermarked_img)
        recovered = self.dual_recovery(watermarked_img, tamper_mask)
        #if np.any(tamper_mask == 255):
        #    try:
        #        import cv2.ximgproc as ximgproc
        #        filtered = ximgproc.guidedFilter(watermarked_img, recovered, radius=1, eps=1)
         #       mask_3ch = cv2.cvtColor(tamper_mask, cv2.COLOR_GRAY2BGR) / 255
          #      recovered = (recovered * (1 - mask_3ch) + filtered * mask_3ch).astype(np.uint8)
        #    except ImportError:
         #       pass
        return tamper_mask, recovered


# ================== 主程序 ==================
if __name__ == '__main__':
    img_path = os.path.join(current_dir, 'lena.png')
    img = cv2.imread(img_path)
    if img is None:
        print("❌ 无法读取 lena.png")
        exit()

    # 固定随机种子（放在循环外，这样每次生成的噪声模块都是完全一致的）
    np.random.seed(42)
    fw = FragileWatermarking()
    watermarked = fw.embed(img)
    h, w, _ = watermarked.shape

    sizes = [8, 16, 32, 64, 128, 256]

    print(f"{'Size':<8} | {'MSE':<10} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'Region PSNR (dB)':<15}")
    print("-" * 65)

    for size in sizes:
        # 左下角篡改
        top, left = h - size, 0
        tampered = watermarked.copy()
        tampered[top:top + size, left:left + size, :] = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)

        # 提取与盲恢复
        mask, recovered = fw.extract_and_verify(tampered)

        # 全图指标
        mse_whole = np.mean((watermarked.astype(np.float64) - recovered.astype(np.float64)) ** 2)
        psnr_whole = 20 * np.log10(255.0 / np.sqrt(mse_whole)) if mse_whole > 0 else 100.0
        ssim_whole = ssim(watermarked, recovered, channel_axis=-1, data_range=255, win_size=3)

        # 局部指标 (Region PSNR)
        orig_region = watermarked[mask == 255]
        rec_region = recovered[mask == 255]

        if len(orig_region) > 0:
            mse_region = np.mean((orig_region.astype(np.float64) - rec_region.astype(np.float64)) ** 2)
            psnr_region = 20 * np.log10(255.0 / np.sqrt(mse_region)) if mse_region > 0 else 100.0
        else:
            psnr_region = float('inf')

        print(
            f"{size}x{size:<3} | {mse_whole:<10.4f} | {psnr_whole:<10.2f} | {ssim_whole:<8.4f} | {psnr_region:<15.2f}")