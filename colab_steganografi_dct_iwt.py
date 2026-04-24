"""
Program eksperimen steganografi berbasis frekuensi (DCT vs IWT) untuk Google Colab.

Cara pakai di Google Colab:
1) Upload file ini ke Colab, atau copy seluruh kode ke satu notebook cell.
2) Jalankan cell, lalu upload citra saat diminta.
3) Hasil metrik dan visualisasi akan tampil, serta file hasil tersimpan di folder kerja Colab.
"""

# Jika dijalankan di Colab, aktifkan instalasi paket (aman dijalankan ulang)
try:
    import google.colab  # type: ignore
    IN_COLAB = True
except Exception:
    IN_COLAB = False

if IN_COLAB:
    # Jalankan hanya di Colab
    !pip -q install opencv-python pywavelets scikit-image matplotlib pandas

import os
import io
import cv2
import pywt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

if IN_COLAB:
    from google.colab import files


# -------------------------------
# Konfigurasi eksperimen
# -------------------------------
TARGET_SIZE = (512, 512)
SEED = 42
DCT_ALPHA = 8.0       # Kekuatan embedding DCT
IWT_BETA = 0.12       # Kekuatan embedding IWT pada subband LL
DCT_COEFF_POS = (4, 3)  # Posisi koefisien frekuensi menengah per blok 8x8
OUTPUT_DIR = "hasil_eksperimen"

np.random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -------------------------------
# Utilitas IO dan preprocessing
# -------------------------------
def upload_and_preprocess_image(target_size=(512, 512)):
    """Upload citra dari pengguna, ubah ke grayscale jika perlu, lalu resize seragam."""
    if IN_COLAB:
        print("Silakan upload satu file citra...")
        uploaded = files.upload()
        if len(uploaded) == 0:
            raise ValueError("Tidak ada file yang diupload.")
        filename = list(uploaded.keys())[0]
        data = uploaded[filename]
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        raise RuntimeError("Fitur upload otomatis hanya tersedia di Colab.")

    if image is None:
        raise ValueError("Gagal membaca file gambar.")

    # Jika citra berwarna/BGRA, konversi ke grayscale
    if len(image.shape) == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    return filename, image.astype(np.uint8)


# -------------------------------
# Pembuatan watermark/pesan numerik
# -------------------------------
def generate_watermark_for_blocks(image_shape, block_size=8):
    """Watermark numerik acak untuk setiap blok 8x8 (nilai -1..1)."""
    h, w = image_shape
    bh, bw = h // block_size, w // block_size
    watermark = np.random.uniform(-1.0, 1.0, size=(bh, bw)).astype(np.float32)
    return watermark


# -------------------------------
# Embedding DCT
# -------------------------------
def embed_dct(cover_img, watermark, alpha=8.0, coeff_pos=(4, 3), block_size=8):
    """
    Menyisipkan watermark pada koefisien DCT frekuensi menengah per blok.
    """
    h, w = cover_img.shape
    stego = np.zeros_like(cover_img, dtype=np.float32)

    bh, bw = watermark.shape
    assert h == bh * block_size and w == bw * block_size, "Ukuran watermark tidak cocok dengan jumlah blok."

    for i in range(bh):
        for j in range(bw):
            y0, y1 = i * block_size, (i + 1) * block_size
            x0, x1 = j * block_size, (j + 1) * block_size
            block = cover_img[y0:y1, x0:x1].astype(np.float32)

            dct_block = cv2.dct(block)
            dct_block[coeff_pos] += alpha * watermark[i, j]
            idct_block = cv2.idct(dct_block)

            stego[y0:y1, x0:x1] = idct_block

    stego = np.clip(np.round(stego), 0, 255).astype(np.uint8)
    return stego


# -------------------------------
# Embedding IWT (aproksimasi integer wavelet)
# -------------------------------
def embed_iwt(cover_img, watermark, beta=0.12, wavelet="haar"):
    """
    Menyisipkan watermark pada subband LL hasil dekomposisi wavelet level-1.
    Catatan: PyWavelets menggunakan representasi float; untuk perilaku integer-like,
    koefisien dimodifikasi lalu hasil direkonstruksi dan dibulatkan.
    """
    coeffs2 = pywt.dwt2(cover_img.astype(np.float32), wavelet)
    LL, (LH, HL, HH) = coeffs2

    # Samakan ukuran watermark dengan LL (mis. 512x512 -> LL 256x256)
    wm_resized = cv2.resize(
        watermark,
        (LL.shape[1], LL.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)

    LL_emb = LL + beta * 255.0 * wm_resized
    stego = pywt.idwt2((LL_emb, (LH, HL, HH)), wavelet)

    stego = np.clip(np.round(stego), 0, 255).astype(np.uint8)

    # Kadang idwt2 menghasilkan 1 piksel lebih besar karena boundary handling
    stego = cv2.resize(stego, (cover_img.shape[1], cover_img.shape[0]), interpolation=cv2.INTER_AREA)
    return stego


# -------------------------------
# Metrik evaluasi kualitas & keamanan
# -------------------------------
def compute_quality_metrics(original, stego):
    mse_val = mean_squared_error(original, stego)
    psnr_val = peak_signal_noise_ratio(original, stego, data_range=255)
    ssim_val = structural_similarity(original, stego, data_range=255)
    return mse_val, psnr_val, ssim_val


def compute_security_metrics(original, stego):
    """
    NPCR: persentase piksel yang berubah
    UACI: rata-rata intensitas perubahan ter-normalisasi
    """
    orig = original.astype(np.uint8)
    stg = stego.astype(np.uint8)

    diff_bin = (orig != stg).astype(np.uint8)
    npcr = (np.sum(diff_bin) / diff_bin.size) * 100.0

    uaci = (np.mean(np.abs(orig.astype(np.int16) - stg.astype(np.int16)) / 255.0)) * 100.0
    return npcr, uaci


# -------------------------------
# Visualisasi & simpan hasil
# -------------------------------
def plot_and_save_results(cover, stego_dct, stego_iwt, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].imshow(cover, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Citra Asli (Cover)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(stego_dct, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Citra Stego - DCT")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(stego_iwt, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("Citra Stego - IWT")
    axes[0, 2].axis("off")

    axes[1, 0].hist(cover.ravel(), bins=256, range=(0, 255), color="black", alpha=0.85)
    axes[1, 0].set_title("Histogram Cover")

    axes[1, 1].hist(stego_dct.ravel(), bins=256, range=(0, 255), color="steelblue", alpha=0.85)
    axes[1, 1].set_title("Histogram Stego DCT")

    axes[1, 2].hist(stego_iwt.ravel(), bins=256, range=(0, 255), color="darkorange", alpha=0.85)
    axes[1, 2].set_title("Histogram Stego IWT")

    plt.tight_layout()
    fig_path = os.path.join(output_dir, "visualisasi_dct_iwt.png")
    plt.savefig(fig_path, dpi=180)
    plt.show()

    # Simpan masing-masing citra
    cv2.imwrite(os.path.join(output_dir, "cover.png"), cover)
    cv2.imwrite(os.path.join(output_dir, "stego_dct.png"), stego_dct)
    cv2.imwrite(os.path.join(output_dir, "stego_iwt.png"), stego_iwt)

    return fig_path


# -------------------------------
# Analisis perbandingan otomatis
# -------------------------------
def comparative_analysis(df_metrics):
    """Menyusun kesimpulan otomatis dari metrik yang dihitung."""

    # Kualitas visual: MSE kecil lebih baik, PSNR/SSIM besar lebih baik
    quality_score_dct = (
        (-df_metrics.loc["DCT", "MSE"]) +
        (df_metrics.loc["DCT", "PSNR"]) +
        (100 * df_metrics.loc["DCT", "SSIM"])
    )
    quality_score_iwt = (
        (-df_metrics.loc["IWT", "MSE"]) +
        (df_metrics.loc["IWT", "PSNR"]) +
        (100 * df_metrics.loc["IWT", "SSIM"])
    )

    # Keamanan: secara relatif, NPCR/UACI lebih tinggi berarti perubahan lebih kuat
    security_score_dct = df_metrics.loc["DCT", "NPCR"] + df_metrics.loc["DCT", "UACI"]
    security_score_iwt = df_metrics.loc["IWT", "NPCR"] + df_metrics.loc["IWT", "UACI"]

    better_quality = "DCT" if quality_score_dct > quality_score_iwt else "IWT"
    better_security = "DCT" if security_score_dct > security_score_iwt else "IWT"

    lines = []
    lines.append("Analisis Perbandingan DCT vs IWT")
    lines.append("- Kualitas visual ditinjau dari MSE (lebih kecil), PSNR & SSIM (lebih besar).")
    lines.append("- Keamanan ditinjau dari NPCR & UACI (lebih besar menunjukkan perubahan piksel lebih kuat).")
    lines.append(f"- Metode unggul untuk kualitas visual: {better_quality}")
    lines.append(f"- Metode unggul untuk keamanan: {better_security}")

    if better_quality == better_security:
        lines.append(f"- Kesimpulan umum: {better_quality} lebih konsisten unggul pada konfigurasi parameter saat ini.")
    else:
        lines.append(
            "- Kesimpulan umum: terdapat trade-off; satu metode unggul di kualitas, "
            "metode lain unggul di keamanan."
        )

    lines.append(
        "- Catatan: hasil sensitif terhadap parameter embedding (alpha/beta), lokasi koefisien DCT, "
        "subband wavelet, dan karakteristik citra uji."
    )

    return "\n".join(lines)


# -------------------------------
# Pipeline utama eksperimen
# -------------------------------
def main():
    filename, cover = upload_and_preprocess_image(TARGET_SIZE)
    print(f"File terpilih: {filename}")
    print(f"Ukuran setelah preprocessing: {cover.shape}")

    # Watermark untuk DCT berbasis blok
    watermark_blocks = generate_watermark_for_blocks(cover.shape, block_size=8)

    # Embedding
    stego_dct = embed_dct(
        cover,
        watermark_blocks,
        alpha=DCT_ALPHA,
        coeff_pos=DCT_COEFF_POS,
        block_size=8,
    )

    stego_iwt = embed_iwt(
        cover,
        watermark_blocks,
        beta=IWT_BETA,
        wavelet="haar",
    )

    # Evaluasi kualitas
    mse_dct, psnr_dct, ssim_dct = compute_quality_metrics(cover, stego_dct)
    mse_iwt, psnr_iwt, ssim_iwt = compute_quality_metrics(cover, stego_iwt)

    # Evaluasi keamanan
    npcr_dct, uaci_dct = compute_security_metrics(cover, stego_dct)
    npcr_iwt, uaci_iwt = compute_security_metrics(cover, stego_iwt)

    metrics_df = pd.DataFrame(
        {
            "MSE": [mse_dct, mse_iwt],
            "PSNR": [psnr_dct, psnr_iwt],
            "SSIM": [ssim_dct, ssim_iwt],
            "NPCR": [npcr_dct, npcr_iwt],
            "UACI": [uaci_dct, uaci_iwt],
        },
        index=["DCT", "IWT"],
    )

    print("\n=== Hasil Evaluasi Numerik ===")
    print(metrics_df.round(4))

    # Simpan tabel metrik
    metrics_csv = os.path.join(OUTPUT_DIR, "metrics_dct_iwt.csv")
    metrics_df.to_csv(metrics_csv, index=True)
    print(f"\nMetrik disimpan ke: {metrics_csv}")

    # Visualisasi
    fig_path = plot_and_save_results(cover, stego_dct, stego_iwt, OUTPUT_DIR)
    print(f"Visualisasi disimpan ke: {fig_path}")

    # Analisis perbandingan
    analysis_text = comparative_analysis(metrics_df)
    print("\n=== Analisis & Kesimpulan ===")
    print(analysis_text)

    # Simpan analisis
    analysis_path = os.path.join(OUTPUT_DIR, "analisis_kesimpulan.txt")
    with open(analysis_path, "w", encoding="utf-8") as f:
        f.write(analysis_text + "\n")
    print(f"Analisis disimpan ke: {analysis_path}")


if __name__ == "__main__":
    main()
