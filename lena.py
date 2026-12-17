import numpy as np
import cv2
import hashlib
import time
import urllib.request
import matplotlib.pyplot as plt

# Глобально увеличиваем шрифт для всех графиков
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 13,
    'figure.titlesize': 18
})

# ==========================================
# 1. ГЕНЕРАЦИЯ ХАОСА
# ==========================================
def generate_chaos(seed, length):
    a, b, c, d = 10.0, 28.0, 8/3, 5.0
    x, y, z, w = seed
    seq = []
    dt = 0.01
    for _ in range(1000):
        dx = a * (y - x); dy = -x * z + b * x - y + w; dz = x * y - c * z; dw = -d * x
        x += dx * dt; y += dy * dt; z += dz * dt; w += dw * dt
    for _ in range(length):
        dx = a * (y - x); dy = -x * z + b * x - y + w; dz = x * y - c * z; dw = -d * x
        x += dx * dt; y += dy * dt; z += dz * dt; w += dw * dt
        seq.append(int(abs(x) * 1000) % 256)
    return np.array(seq, dtype=np.uint8)

# ==========================================
# 2. ШИФРОВАНИЕ
# ==========================================
def encrypt_image(img_array, key="secret", nonce="unique"):
    h, w = img_array.shape
    hash_hex = hashlib.sha256((key + nonce).encode()).hexdigest()
    seed = [int(hash_hex[0:8], 16)/1e9, int(hash_hex[8:16], 16)/1e9,
            int(hash_hex[16:24], 16)/1e9, int(hash_hex[24:32], 16)/1e9]
    seed = [s if s > 0.1 else s + 1.0 for s in seed]
    block_size = [8, 16, 32][int(hash_hex[:2], 16) % 3]
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    img_padded = np.pad(img_array, ((0, pad_h), (0, pad_w)), mode='constant')
    h_pad, w_pad = img_padded.shape
    chaos = generate_chaos(seed, h_pad * w_pad)
    encrypted = np.zeros_like(img_padded)
    idx = 0
    global_prev = 0
    for i in range(0, h_pad, block_size):
        for j in range(0, w_pad, block_size):
            block = img_padded[i:i+block_size, j:j+block_size]
            block_chaos = chaos[idx:idx+block_size*block_size]
            perm = np.argsort(block_chaos)
            permuted = block.flatten()[perm]
            enc_flat = np.zeros(block.size, dtype=np.int64)
            for k in range(block.size):
                val = (int(permuted[k]) + int(block_chaos[k]) + global_prev**3) % 256
                enc_flat[k] = val
                global_prev = val
            enc_block = enc_flat.astype(np.uint8).reshape(block.shape)
            encrypted[i:i+block_size, j:j+block_size] = enc_block
            idx += block_size * block_size
    return encrypted[:h, :w], block_size, seed

# ==========================================
# 3. ДЕШИФРОВАНИЕ
# ==========================================
def decrypt_image(enc_array, block_size, seed, original_shape):
    h, w = enc_array.shape
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    enc_padded = np.pad(enc_array, ((0, pad_h), (0, pad_w)), mode='constant')
    h_pad, w_pad = enc_padded.shape
    chaos = generate_chaos(seed, h_pad * w_pad)
    decrypted = np.zeros_like(enc_padded)
    idx = 0
    global_prev = 0
    for i in range(0, h_pad, block_size):
        for j in range(0, w_pad, block_size):
            block = enc_padded[i:i+block_size, j:j+block_size]
            block_chaos = chaos[idx:idx+block_size*block_size]
            dec_flat = np.zeros(block.size, dtype=np.int64)
            for k in range(block.size):
                val = (int(block.flatten()[k]) - int(block_chaos[k]) - global_prev**3) % 256
                dec_flat[k] = val
                global_prev = int(block.flatten()[k])
            perm = np.argsort(block_chaos)
            orig_flat = np.zeros(block.size, dtype=np.int64)
            orig_flat[perm] = dec_flat
            dec_block = orig_flat.astype(np.uint8).reshape(block.shape)
            decrypted[i:i+block_size, j:j+block_size] = dec_block
            idx += block_size * block_size
    return decrypted[:original_shape[0], :original_shape[1]]

# ==========================================
# 4. МЕТРИКИ
# ==========================================
def entropy(img):
    hist = np.histogram(img, bins=256, range=(0, 256))[0]
    p = hist / hist.sum()
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def correlation(img):
    x = img[:, :-1].flatten().astype(float)
    y = img[:, 1:].flatten().astype(float)
    return np.corrcoef(x, y)[0, 1]

def npcr_uaci(img1, img2):
    diff = img1 != img2
    npcr = np.sum(diff) / diff.size * 100
    uaci = np.mean(np.abs(img1.astype(float) - img2.astype(float))) / 255 * 100
    return npcr, uaci

# ==========================================
# 5. ЗАГРУЗКА ИЗ GITHUB
# ==========================================
def load_images_from_github():
    urls = {
        "Cameraman": "https://raw.githubusercontent.com/antimatter15/cameraman/master/cameraman.png",
        "Peppers": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg",
        "Barbara": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/messi5.jpg"
    }
    headers = {'User-Agent': 'Mozilla/5.0'}
    images = {}
    for name, url in urls.items():
        try:
            req = urllib.request.Request(url, headers=headers)
            response = urllib.request.urlopen(req, timeout=15)
            arr = np.asarray(bytearray(response.read()), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (256, 256))
                images[name] = img
        except Exception as e:
            print(f"Не удалось загрузить {name}: {e}")
    return images

# ==========================================
# 6. ГЛАВНЫЙ БЛОК
# ==========================================
if __name__ == "__main__":
    images = load_images_from_github()
    if not images:
        print("Ошибка загрузки.")
        exit()

    names = list(images.keys())
    enc_times, dec_times = [], []
    results = []
    encrypted_images, decrypted_images = {}, {}

    for name in names:
        img = images[name]

        # Замер времени шифрования (5 прогонов)
        t_enc = []
        for _ in range(5):
            start = time.time()
            enc_img, bsize, seed = encrypt_image(img)
            t_enc.append((time.time() - start) * 1000)
        avg_enc = np.mean(t_enc)
        enc_times.append(avg_enc)

        # Замер времени дешифрования (5 прогонов)
        t_dec = []
        for _ in range(5):
            start = time.time()
            dec_img = decrypt_image(enc_img, bsize, seed, img.shape)
            t_dec.append((time.time() - start) * 1000)
        avg_dec = np.mean(t_dec)
        dec_times.append(avg_dec)

        encrypted_images[name] = enc_img
        decrypted_images[name] = dec_img

        H_enc = entropy(enc_img)
        C_orig = correlation(img)
        C_enc = correlation(enc_img)

        # NPCR / UACI: меняем 1 пиксель
        img_mod = img.copy()
        img_mod[0, 0] = np.uint8((int(img_mod[0, 0]) + 1) % 256)
        enc_mod, _, _ = encrypt_image(img_mod)
        npcr, uaci = npcr_uaci(enc_img, enc_mod)

        results.append((H_enc, C_orig, C_enc, npcr, uaci))

        print(f"{name:<12} | Ent={H_enc:.4f} | Corr_orig={C_orig:.4f} | Corr_enc={C_enc:.4f} | NPCR={npcr:.2f}% | UACI={uaci:.2f}% | Enc={avg_enc:.1f}ms | Dec={avg_dec:.1f}ms")

    # ==========================================
    # FIG 1: Оригинал / Шифр / Расшифровка
    # ==========================================
    fig, axes = plt.subplots(len(images), 3, figsize=(18, 6 * len(images)), constrained_layout=True)
    for row, name in enumerate(names):
        axes[row, 0].imshow(images[name], cmap='gray')
        axes[row, 0].set_title(f"{name}: Original", fontsize=16)
        axes[row, 0].axis('off')
        axes[row, 1].imshow(encrypted_images[name], cmap='gray')
        axes[row, 1].set_title(f"{name}: Encrypted", fontsize=16)
        axes[row, 1].axis('off')
        axes[row, 2].imshow(decrypted_images[name], cmap='gray')
        axes[row, 2].set_title(f"{name}: Decrypted", fontsize=16)
        axes[row, 2].axis('off')
    plt.savefig('fig1_comparison.png', dpi=300)
    plt.show()

    # ==========================================
    # FIG 2: Время шифрования/дешифрования
    # ==========================================
    plt.figure(figsize=(12, 6))
    x = np.arange(len(names))
    width = 0.35
    plt.bar(x - width/2, enc_times, width, label='Encryption', color='blue')
    plt.bar(x + width/2, dec_times, width, label='Decryption', color='green')
    plt.xlabel('Images', fontsize=15)
    plt.ylabel('Time (ms)', fontsize=15)
    plt.title('Average Encryption and Decryption Time per Image', fontsize=17)
    plt.xticks(x, names, fontsize=13)
    plt.yticks(fontsize=13)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig('fig2_time.png', dpi=300)
    plt.show()

    # ==========================================
    # FIG 3: Гистограммы (исправленные отступы)
    # ==========================================
    fig, axes = plt.subplots(
        len(images), 2,
        figsize=(14, 6.5 * len(images)),
        constrained_layout=True
    )
    for row, name in enumerate(names):
        axes[row, 0].hist(images[name].flatten(), bins=256, range=(0, 256), color='blue', alpha=0.7)
        axes[row, 0].set_title(f"{name}: Histogram (Original)", fontsize=16)
        axes[row, 0].set_xlim([0, 256])
        axes[row, 1].hist(encrypted_images[name].flatten(), bins=256, range=(0, 256), color='red', alpha=0.7)
        axes[row, 1].set_title(f"{name}: Histogram (Encrypted)", fontsize=16)
        axes[row, 1].set_xlim([0, 256])
    plt.savefig('fig3_histograms.png', dpi=300)
    plt.show()

    # ==========================================
    # FIG 4: Профили пикселей (исправленные отступы)
    # ==========================================
    fig, axes = plt.subplots(
        len(images), 2,
        figsize=(14, 6.5 * len(images)),
        constrained_layout=True
    )
    for row, name in enumerate(names):
        axes[row, 0].plot(images[name][128, :], color='blue', linewidth=1.5)
        axes[row, 0].set_title(f"{name}: Pixel Profile (Row 128, Original)", fontsize=16)
        axes[row, 0].set_ylim([0, 256])
        axes[row, 1].plot(encrypted_images[name][128, :], color='red', linewidth=1.5)
        axes[row, 1].set_title(f"{name}: Pixel Profile (Row 128, Encrypted)", fontsize=16)
        axes[row, 1].set_ylim([0, 256])
    plt.savefig('fig4_profiles.png', dpi=300)
    plt.show()

    print("\nГотово. Сохранены файлы: fig1_comparison.png, fig2_time.png, fig3_histograms.png, fig4_profiles.png")