import os
import numpy as np
import cv2
import sys
from skimage.metrics import structural_similarity as ssim

# 获取当前脚本所在的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))


class FragileWatermarking:
    def __init__(self, use_subblock_quant=True, use_postprocess=True):
        self.block_size = 4
        self.quant_levels = 8
        self.quant_step = 256 // self.quant_levels
        self.dequant_values = np.array([self.quant_step // 2 + i * self.quant_step for i in range(self.quant_levels)],
                                       dtype=np.uint8)
        self.use_subblock_quant = use_subblock_quant
        self.use_postprocess = use_postprocess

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
        return (abs_vals[:4] >= aa).astype(np.uint8)

    def generate_recovery_bits(self, block):
        if self.use_subblock_quant:
            sub_means = np.zeros(4, dtype=np.float32)
            sub_means[0] = np.mean(block[0:2, 0:2])
            sub_means[1] = np.mean(block[0:2, 2:4])
            sub_means[2] = np.mean(block[2:4, 0:2])
            sub_means[3] = np.mean(block[2:4, 2:4])
            quantized = (sub_means // self.quant_step).astype(np.uint8)
            quantized = np.clip(quantized, 0, self.quant_levels - 1)
            val = (quantized[0] << 9) | (quantized[1] << 6) | (quantized[2] << 3) | quantized[3]
        else:
            mean_val = np.mean(block)
            q = int(mean_val // self.quant_step)
            q = np.clip(q, 0, self.quant_levels - 1)
            val = q << 9
        return np.array([(val >> i) & 1 for i in range(11, -1, -1)], dtype=np.uint8)

    def _recovery_from_bits(self, bits):
        val = 0
        for b in bits: val = (val << 1) | int(b)
        if self.use_subblock_quant:
            q0, q1 = (val >> 9) & 0x07, (val >> 6) & 0x07
            q2, q3 = (val >> 3) & 0x07, val & 0x07
            means = self.dequant_values[[q0, q1, q2, q3]].astype(np.uint8)
            small = np.array([[means[0], means[1]], [means[2], means[3]]], dtype=np.uint8)
            large = cv2.resize(small, (4, 4), interpolation=cv2.INTER_LINEAR)
        else:
            q = (val >> 9) & 0x07
            large = np.full((4, 4), self.dequant_values[q], dtype=np.uint8)
        return np.clip(large, 0, 255).astype(np.uint8)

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

    def _postprocess(self, recovered, guide_img, mask):
        try:
            import cv2.ximgproc as ximgproc
            filtered = ximgproc.guidedFilter(guide_img, recovered, radius=1, eps=1)
            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
            return (recovered * (1 - mask_3ch) + filtered * mask_3ch).astype(np.uint8)
        except ImportError:
            return cv2.inpaint(recovered, mask.astype(np.uint8), 3, cv2.INPAINT_NS)

    def extract_and_verify(self, watermarked_img):
        tamper_mask = self.tamper_detection(watermarked_img)
        recovered = self.dual_recovery(watermarked_img, tamper_mask)
        if self.use_postprocess and np.any(tamper_mask == 255):
            recovered = self._postprocess(recovered, watermarked_img, tamper_mask)
        return tamper_mask, recovered


# ================== 全局噪声对比主程序 ==================
def add_salt_pepper_noise(image, amount=0.05):
    noisy = image.copy()
    num_salt = np.ceil(amount * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    noisy[tuple(coords)] = 255
    num_pepper = np.ceil(amount * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
    noisy[tuple(coords)] = 0
    return noisy


def add_gaussian_noise(image, mean=0, sigma=10):
    gauss = np.random.normal(mean, sigma, image.shape)
    noisy = np.clip(image + gauss, 0, 255).astype(np.uint8)
    return noisy


def calculate_metrics(original, recovered, mask=None):
    mse = np.mean((original.astype(np.float64) - recovered.astype(np.float64)) ** 2)
    psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
    ssim_val = ssim(original, recovered, channel_axis=-1, data_range=255, win_size=3)

    region_psnr = float('inf')
    if mask is not None and np.any(mask == 255):
        mse_region = np.mean(
            (original[mask == 255].astype(np.float64) - recovered[mask == 255].astype(np.float64)) ** 2)
        region_psnr = 20 * np.log10(255.0 / np.sqrt(mse_region)) if mse_region > 0 else float('inf')
    return psnr, ssim_val, region_psnr


if __name__ == '__main__':
    # 直接使用绝对路径去读当前项目下的 lena.png
    img_path = os.path.join(current_dir, 'lena.png')
    print(f"正在读取图像路径: {img_path}")

    img = cv2.imread(img_path)
    if img is None:
        print("❌ 依然读取失败，请检查 lena.png 是否是损坏的文件。")
        exit()

    print(f"✅ 图像读取成功！尺寸: {img.shape}")

    # 嵌入水印
    fw_base = FragileWatermarking()
    watermarked = fw_base.embed(img)

    # 生成全局噪声攻击图像
    print("\n--- 生成全局噪声图像 ---")
    noise_types = {
        "Salt_and_Pepper_5%": add_salt_pepper_noise(watermarked, amount=0.05),
        "Gaussian_sigma10": add_gaussian_noise(watermarked, sigma=10)
    }

    for noise_name, noisy_img in noise_types.items():
        print(f"\n" + "=" * 50)
        print(f"测试噪声类型: {noise_name}")
        print("=" * 50)

        # (A) 无引导滤波恢复
        fw_no_gf = FragileWatermarking(use_postprocess=False)
        mask_A, rec_A = fw_no_gf.extract_and_verify(noisy_img)
        psnr_A, ssim_A, r_psnr_A = calculate_metrics(watermarked, rec_A, mask_A)

        # (B) 有引导滤波恢复
        fw_with_gf = FragileWatermarking(use_postprocess=True)
        mask_B, rec_B = fw_with_gf.extract_and_verify(noisy_img)
        psnr_B, ssim_B, r_psnr_B = calculate_metrics(watermarked, rec_B, mask_B)

        # 打印结果
        print(f"[无引导滤波] 全图 PSNR: {psnr_A:.2f} dB, 局部 PSNR: {r_psnr_A:.2f} dB, SSIM: {ssim_A:.4f}")
        print(f"[有引导滤波] 全图 PSNR: {psnr_B:.2f} dB, 局部 PSNR: {r_psnr_B:.2f} dB, SSIM: {ssim_B:.4f}")
        print(f"--> 引导滤波带来的提升: {psnr_B - psnr_A:.2f} dB")

        # 保存图片用于论文对比
        cv2.imwrite(f'{noise_name}_Noisy.jpg', noisy_img)
        cv2.imwrite(f'{noise_name}_Mask.jpg', mask_A)
        cv2.imwrite(f'{noise_name}_Recovered_Without_GF.jpg', rec_A)
        cv2.imwrite(f'{noise_name}_Recovered_With_GF.jpg', rec_B)

    print("\n所有对比图片已保存到当前目录，请查看 *_Without_GF.jpg 和 *_With_GF.jpg。")