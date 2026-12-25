import numpy as np
import cv2
import hashlib
import time
import urllib.request
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
    'figure.titlesize': 18,
})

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

def encrypt_block(block, chaos_seq):
    size = block.size
    flat = block.flatten()
    perm = np.argsort(chaos_seq[:size])
    permuted = flat[perm]

    enc1 = np.zeros(size, dtype=np.int64)
    prev = 0
    for i in range(size):
        x = int(permuted[i]) ^ int(chaos_seq[i])
        enc1[i] = (x + prev ** 3) % 256
        prev = enc1[i]

    enc2 = np.zeros(size, dtype=np.int64)
    prev = 0
    for i in range(size - 1, -1, -1):
        x = int(enc1[i]) ^ int(chaos_seq[i])
        enc2[i] = (x + prev ** 3) % 256
        prev = enc2[i]

    return enc2.astype(np.uint8).reshape(block.shape)

def decrypt_block(block, chaos_seq):
    size = block.size
    flat = block.flatten().astype(np.int64)

    dec1 = np.zeros(size, dtype=np.int64)
    prev = 0
    for i in range(size - 1, -1, -1):
        x = (int(flat[i]) - prev ** 3) % 256
        dec1[i] = x ^ int(chaos_seq[i])
        prev = flat[i]

    dec2 = np.zeros(size, dtype=np.int64)
    prev = 0
    for i in range(size):
        x = (int(dec1[i]) - prev ** 3) % 256
        dec2[i] = x ^ int(chaos_seq[i])
        prev = dec1[i]

    perm = np.argsort(chaos_seq[:size])
    orig = np.zeros(size, dtype=np.int64)
    orig[perm] = dec2
    return orig.astype(np.uint8).reshape(block.shape)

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

    enc1 = np.zeros_like(img_padded)
    global_prev = np.zeros((block_size, block_size), dtype=np.int64)
    idx = 0
    for i in range(0, h_pad, block_size):
        for j in range(0, w_pad, block_size):
            block = img_padded[i:i+block_size, j:j+block_size].astype(np.int64)
            block = (block + global_prev) % 256
            block_chaos = chaos[idx:idx+block_size*block_size]
            enc_block = encrypt_block(block.astype(np.uint8), block_chaos)
            enc1[i:i+block_size, j:j+block_size] = enc_block
            global_prev = enc_block.astype(np.int64)
            idx += block_size * block_size

    encrypted = np.zeros_like(img_padded)
    global_prev = np.zeros((block_size, block_size), dtype=np.int64)
    idx = h_pad * w_pad
    for i in range(h_pad - block_size, -1, -block_size):
        for j in range(w_pad - block_size, -1, -block_size):
            idx -= block_size * block_size
            block = enc1[i:i+block_size, j:j+block_size].astype(np.int64)
            block = (block + global_prev) % 256
            block_chaos = chaos[idx:idx+block_size*block_size]
            enc_block = encrypt_block(block.astype(np.uint8), block_chaos)
            encrypted[i:i+block_size, j:j+block_size] = enc_block
            global_prev = enc_block.astype(np.int64)

    return encrypted[:h, :w], block_size, seed

def decrypt_image(enc_array, block_size, seed, original_shape):
    h, w = enc_array.shape
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    enc_padded = np.pad(enc_array, ((0, pad_h), (0, pad_w)), mode='constant')
    h_pad, w_pad = enc_padded.shape
    chaos = generate_chaos(seed, h_pad * w_pad)

    dec1 = np.zeros_like(enc_padded)
    global_prev = np.zeros((block_size, block_size), dtype=np.int64)
    idx = h_pad * w_pad
    for i in range(h_pad - block_size, -1, -block_size):
        for j in range(w_pad - block_size, -1, -block_size):
            idx -= block_size * block_size
            block = enc_padded[i:i+block_size, j:j+block_size]
            block_chaos = chaos[idx:idx+block_size*block_size]
            dec_block = decrypt_block(block, block_chaos)
            dec_block = (dec_block.astype(np.int64) - global_prev) % 256
            dec1[i:i+block_size, j:j+block_size] = dec_block.astype(np.uint8)
            global_prev = block.astype(np.int64)

    decrypted = np.zeros_like(enc_padded)
    global_prev = np.zeros((block_size, block_size), dtype=np.int64)
    idx = 0
    for i in range(0, h_pad, block_size):
        for j in range(0, w_pad, block_size):
            block = dec1[i:i+block_size, j:j+block_size]
            block_chaos = chaos[idx:idx+block_size*block_size]
            dec_block = decrypt_block(block, block_chaos)
            dec_block = (dec_block.astype(np.int64) - global_prev) % 256
            decrypted[i:i+block_size, j:j+block_size] = dec_block.astype(np.uint8)
            global_prev = block.astype(np.int64)
            idx += block_size * block_size

    return decrypted[:original_shape[0], :original_shape[1]]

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

def npcr_uaci_random(img, enc_func, n_trials=100, delta=1):
    npcrs, uacis = [], []
    h, w = img.shape
    for _ in range(n_trials):
        i = np.random.randint(0, h)
        j = np.random.randint(0, w)
        img_mod = img.copy()
        img_mod[i, j] = (int(img_mod[i, j]) + delta) % 256
        enc1, _, _ = enc_func(img)
        enc2, _, _ = enc_func(img_mod)
        npcr, uaci = npcr_uaci(enc1, enc2)
        npcrs.append(npcr)
        uacis.append(uaci)
    return np.mean(npcrs), np.min(npcrs), np.mean(uacis), np.min(uacis)

def load_images_from_github():
    urls = {
        "Baboon": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg",
        "Butterfly": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/butterfly.jpg",
        "StarryNight": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/starry_night.jpg"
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

if __name__ == "__main__":
    images = load_images_from_github()
    if not images:
        print("Ошибка загрузки.")
        exit()
    names = list(images.keys())
    enc_times, dec_times = [], []
    results = []
    print(f"\n{'Image':<15} | {'Entropy':<10} | {'Corr(orig)':<10} | {'Corr(enc)':<10} | {'NPCR(%)':<10} | {'UACI(%)':<10} | {'Enc(ms)':<10} | {'Dec(ms)':<10}")
    print("-" * 100)
    encrypted_images, decrypted_images = {}, {}
    for name in names:
        img = images[name]
        t_enc = []
        for _ in range(5):
            start = time.time()
            enc_img, bsize, seed = encrypt_image(img)
            t_enc.append((time.time() - start) * 1000)
        avg_enc = np.mean(t_enc)
        enc_times.append(avg_enc)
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
        img_mod = img.copy()
        img_mod[0, 0] = np.uint8((int(img_mod[0, 0]) + 1) % 256)
        enc_mod, _, _ = encrypt_image(img_mod)
        npcr, uaci = npcr_uaci(enc_img, enc_mod)
        results.append((H_enc, C_orig, C_enc, npcr, uaci))
        print(f"{name:<15} | {H_enc:.4f}     | {C_orig:.4f}     | {C_enc:.4f}     | {npcr:.2f}     | {uaci:.2f}     | {avg_enc:.1f}      | {avg_dec:.1f}")
    avg_res = np.mean(results, axis=0)
    print("-" * 100)
    print(f"{'AVERAGE':<15} | {avg_res[0]:.4f}     | {avg_res[1]:.4f}     | {avg_res[2]:.4f}     | {avg_res[3]:.2f}     | {avg_res[4]:.2f}     | {np.mean(enc_times):.1f}      | {np.mean(dec_times):.1f}")

    print("\n=== Random pixels: average and minimum NPCR/UACI ===")
    for name in names:
        img = images[name]
        for delta in (1, 2, 4):
            m_npcr, min_npcr, m_uaci, min_uaci = npcr_uaci_random(img, encrypt_image, n_trials=100, delta=delta)
            print(f"{name:<15} delta={delta} | NPCR: mean {m_npcr:.2f}%, min {min_npcr:.2f}% | UACI: mean {m_uaci:.2f}%, min {min_uaci:.2f}%")

    fig, axes = plt.subplots(len(images), 3, figsize=(18, 5 * len(images)))
    for row, name in enumerate(names):
        axes[row, 0].imshow(images[name], cmap='gray'); axes[row, 0].set_title(f"{name}: Original"); axes[row, 0].axis('off')
        axes[row, 1].imshow(encrypted_images[name], cmap='gray'); axes[row, 1].set_title(f"{name}: Encrypted"); axes[row, 1].axis('off')
        axes[row, 2].imshow(decrypted_images[name], cmap='gray'); axes[row, 2].set_title(f"{name}: Decrypted"); axes[row, 2].axis('off')
    plt.tight_layout(); plt.show()

    plt.figure(figsize=(12, 6))
    x = np.arange(len(names)); width = 0.35
    plt.bar(x - width/2, enc_times, width, label='Encryption', color='blue')
    plt.bar(x + width/2, dec_times, width, label='Decryption', color='green')
    plt.xlabel('Images'); plt.ylabel('Time (ms)'); plt.title('Average Encryption and Decryption Time per Image')
    plt.xticks(x, names); plt.legend(); plt.tight_layout(); plt.show()

    fig, axes = plt.subplots(len(images), 2, figsize=(14, 6 * len(images)), constrained_layout=True)
    for row, name in enumerate(names):
        axes[row, 0].hist(images[name].flatten(), bins=256, range=(0, 256), color='blue', alpha=0.7)
        axes[row, 0].set_title(f"{name}: Histogram (Original)")
        axes[row, 0].set_xlim([0, 256])
        axes[row, 0].set_ylabel("Frequency")
        axes[row, 1].hist(encrypted_images[name].flatten(), bins=256, range=(0, 256), color='red', alpha=0.7)
        axes[row, 1].set_title(f"{name}: Histogram (Encrypted)")
        axes[row, 1].set_xlim([0, 256])
        axes[row, 1].set_ylabel("Frequency")
    fig.suptitle("Histograms of Original and Encrypted Images", fontsize=20)
    plt.show()

    fig, axes = plt.subplots(len(images), 2, figsize=(14, 6 * len(images)), constrained_layout=True)
    for row, name in enumerate(names):
        axes[row, 0].plot(images[name][128, :], color='blue')
        axes[row, 0].set_title(f"{name}: Pixel Profile (Row 128, Original)")
        axes[row, 0].set_ylim([0, 256])
        axes[row, 0].set_ylabel("Pixel Value")
        axes[row, 0].set_xlabel("Column")
        axes[row, 1].plot(encrypted_images[name][128, :], color='red')
        axes[row, 1].set_title(f"{name}: Pixel Profile (Row 128, Encrypted)")
        axes[row, 1].set_ylim([0, 256])
        axes[row, 1].set_ylabel("Pixel Value")
        axes[row, 1].set_xlabel("Column")
    fig.suptitle("Pixel Profiles (Row 128) for Original and Encrypted Images", fontsize=20)
    plt.show()