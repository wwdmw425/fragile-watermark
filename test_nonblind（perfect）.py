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
        small = np.array([[means[0], means[1]], [means[2], means[3]]], dtype=np.uint8)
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
                    i, j = ti * self.block_size, tj * self.block_size
                    if np.any(tamper_mask[i:i + self.block_size, j:j + self.block_size] == 255):
                        tampered_blocks.append((ti, tj))
            for ti, tj in tampered_blocks:
                idx = ti * blocks_w + tj
                map_idx = self._get_mapping_index(idx, total_blocks)
                mi = map_idx // blocks_w
                mj = map_idx % blocks_w
                mi_p, mj_p = mi * self.block_size, mj * self.block_size
                if not np.any(tamper_mask[mi_p:mi_p + self.block_size, mj_p:mj_p + self.block_size] == 255):
                    map_block = blocks[map_idx]
                    rec_bits = self.extract_recovery_bits(map_block)
                    val_block = self._recovery_from_bits(rec_bits)
                    recovered[ti * self.block_size:ti * self.block_size + self.block_size,
                    tj * self.block_size:tj * self.block_size + self.block_size, ch] = val_block
        return recovered

    def embed(self, img):
        if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w, c = img.shape
        h_new = (h // self.block_size) * self.block_size
        w_new = (w // self.block_size) * self.block_size
        if h != h_new or w != w_new: img = cv2.resize(img, (w_new, h_new))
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

    def _postprocess(self, recovered, guide_img, mask):
        try:
            import cv2.ximgproc as ximgproc
            filtered = ximgproc.guidedFilter(guide_img, recovered, radius=1, eps=1)
            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255
            result = recovered * (1 - mask_3ch) + filtered * mask_3ch
            return result.astype(np.uint8)
        except ImportError:
            inpaint_mask = mask.astype(np.uint8)
            result = cv2.inpaint(recovered, inpaint_mask, 3, cv2.INPAINT_NS)
            return result

    # 【关键修改】：增加了 guide_img 参数，允许传入原始水印图
    def extract_and_verify(self, watermarked_img, guide_img=None):
        tamper_mask = self.tamper_detection(watermarked_img)
        recovered = self.dual_recovery(watermarked_img, tamper_mask)

        # 如果没传 guide_img，默认使用接收到的水印图（盲）
        if guide_img is None:
            guide_img = watermarked_img

        if np.any(tamper_mask == 255):
            recovered = self._postprocess(recovered, guide_img, tamper_mask)
        return tamper_mask, recovered


if __name__ == '__main__':
    img_path = os.path.join(current_dir, 'lena.png')
    img = cv2.imread(img_path)
    if img is None:
        print("❌ 无法读取 lena.png！")
        exit()

    np.random.seed(42)
    fw = FragileWatermarking()

    # 1. 原始嵌入
    watermarked = fw.embed(img)
    h, w, _ = watermarked.shape

    # 2. 模拟 64x64 区域覆盖攻击
    size = 64
    top, left = h - size, 0
    tampered = watermarked.copy()
    tampered[top:top + size, left:left + size, :] = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)

    # =========================================================
    # 【测试 A】盲恢复 (Blind) - 引导图用受污染的 tampered
    # =========================================================
    mask_A, rec_A = fw.extract_and_verify(tampered, guide_img=tampered)
    mse_whole_A = np.mean((watermarked.astype(np.float64) - rec_A.astype(np.float64)) ** 2)
    psnr_whole_A = 20 * np.log10(255.0 / np.sqrt(mse_whole_A))

    orig_region = watermarked[mask_A == 255]
    rec_region_A = rec_A[mask_A == 255]
    mse_region_A = np.mean((orig_region.astype(np.float64) - rec_region_A.astype(np.float64)) ** 2)
    psnr_region_A = 20 * np.log10(255.0 / np.sqrt(mse_region_A))

    # =========================================================
    # 【测试 B】非盲恢复 (Non-Blind) - 引导图用原始水印图（作弊）
    # =========================================================
    mask_B, rec_B = fw.extract_and_verify(tampered, guide_img=watermarked)
    mse_whole_B = np.mean((watermarked.astype(np.float64) - rec_B.astype(np.float64)) ** 2)
    psnr_whole_B = 20 * np.log10(255.0 / np.sqrt(mse_whole_B))

    rec_region_B = rec_B[mask_B == 255]
    mse_region_B = np.mean((orig_region.astype(np.float64) - rec_region_B.astype(np.float64)) ** 2)
    psnr_region_B = 20 * np.log10(255.0 / np.sqrt(mse_region_B))

    print("\n========== 实验结果对比 (64x64) ==========")
    print(f"【测试 A：盲恢复 Blind】引导图 = 篡改图")
    print(f"  >> 全图 PSNR: {psnr_whole_A:.2f} dB | 局部 PSNR: {psnr_region_A:.2f} dB")
    print(f"【测试 B：非盲恢复 Non-Blind】引导图 = 原始水印图 (作弊)")
    print(f"  >> 全图 PSNR: {psnr_whole_B:.2f} dB | 局部 PSNR: {psnr_region_B:.2f} dB")
    print("==========================================")