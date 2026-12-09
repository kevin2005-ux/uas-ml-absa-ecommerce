# Analisis dan Klasifikasi Sentimen Berbasis Aspek (ABSA) pada Ulasan Fesyen Shopee Menggunakan Machine Learning dan Deep Learning

## Identitas Kelompok

| Nama | NIM | Program Studi |
| ----- | ----- | ----- |
| Anggi Wahyu Saputra | 244311004 | Teknologi Rekayasa Perangkat Lunak |
| Kevin Rafael Suryatmoko | 244311017 | Teknologi Rekayasa Perangkat Lunak |

* **Mata Kuliah:** Machine Learning / Pembelajaran Mesin
* **Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.
* **Tahun Akademik:** 2026 / 2027
* **Aplikasi Web (Streamlit):** [Buka Aplikasi Online](https://absa-fashion.streamlit.app/) *(ganti dengan URL aplikasi setelah deploy)*
* **Model IndoBERT (Hugging Face):** [Unduh Model](https://huggingface.co/anggiwahyu/IndoBert-PNM) *(ganti dengan URL repositori model)*
* **Dokumentasi Lengkap:** [Laporan Proyek ML (L-M-O-P)](docs/Laporan_Proyek_ML_LMOP.md)

## Deskripsi Proyek

Proyek ini mengklasifikasikan sentimen ulasan produk fesyen berbahasa Indonesia di Shopee secara otomatis **per aspek** (*Aspect-Based Sentiment Analysis*, ABSA). Setiap ulasan diprediksi pada **6 aspek**, yaitu `kualitas`, `bahan`, `ukuran`, `desain`, `warna`, dan `kenyamanan`, dengan **3 kelas** sentimen: **Negatif (`0`)**, **Netral (`1`)**, dan **Positif (`2`)**. Aspek yang tidak dibahas dalam ulasan diberi label netral. Tugas ini disebut klasifikasi *multi-output multiclass* karena satu ulasan menghasilkan 6 prediksi sekaligus.

Satu label per ulasan sering menyembunyikan keluhan. Misalnya, ulasan yang memuji bahan tetapi mengeluhkan warna cenderung terbaca "positif". Dengan ABSA, penjual dapat melihat aspek produk mana yang dikeluhkan. Melalui perbandingan pendekatan *Machine Learning* dan *Deep Learning* berbasis kerangka **ML Lifecycle (L-M-O-P)**, proyek ini mengevaluasi seberapa baik masing-masing model mendeteksi sentimen per aspek, terutama keluhan (kelas negatif) yang jumlahnya sangat sedikit.

## Dataset

Penelitian ini memakai dataset ulasan fesyen Shopee berbahasa Indonesia berlabel aspek:

1. **Shopee Fashion Reviews (Indonesian)**: [Kaggle (`jareedhnnn`)](https://www.kaggle.com/datasets/jareedhnnn/shopee-fashion-reviews-indonesian), file `dataset_labeled_v6.xlsx` (**6.158 baris**, 6 kolom aspek berlabel).

**Ringkasan Statistik Dataset:**

* **Total Data Mentah:** 6.158 baris
* **Total Data Bersih (setelah *cleaning*, deduplikasi, dan filter minimal 3 kata):** 6.120 baris unik. Sebanyak 1.032 ulasan tidak membahas aspek apa pun (semua aspek netral).
* **Ketimpangan kelas ekstrem:** kelas `Negatif` hanya sekitar 3% data (misalnya `aspek_kualitas`: 2,9% negatif, 79,7% netral, 17,3% positif). Pada data latih, jumlah contoh negatif hanya 53 sampai 216 per aspek.
* **Pembagian Data (80 : 20, `random_state=42`):**
  * **Training Set:** 4.896 sampel
  * **Test Set:** 1.224 sampel (hanya 10 dan 15 contoh negatif untuk `aspek_desain` dan `aspek_kenyamanan`)
  * **Khusus IndoBERT:** 10% data latih dipakai sebagai *validation set* untuk *early stopping*, sehingga Train 4.406 dan Validation 490.

## Metode

Pengembangan sistem mengikuti kerangka **ML Lifecycle (L-M-O-P)** dengan membandingkan tiga tingkat kompleksitas model:

1. **Preprocessing & Ekstraksi Fitur:**
   * Pembersihan teks: *lowercase*, penghapusan awalan templat Shopee (`kualitas:`, `warna:`, dan sebagainya), penghapusan angka, tanda baca, dan emoji, dengan **kata negasi dipertahankan** (`tidak`, `kurang`, `bukan`).
   * **TF-IDF Vectorizer** (unigram dan bigram) untuk model *Machine Learning*.
   * **Tokenizer IndoBERT** (`max_length=128`) untuk model *Deep Learning*.

2. **Model 1 – Baseline Model: Logistic Regression (`MultiOutputClassifier`)**

   Model linear dengan TF-IDF (1,2), `class_weight="balanced"`, dan *tuning* `RandomizedSearchCV` (`max_features=5000`, `min_df=2`, `sublinear_tf=True`, `C=3`).

3. **Model 2 – Advanced ML Model: LightGBM + ClassifierChain**

   *Gradient boosting* berantai agar prediksi satu aspek dapat memakai prediksi aspek lain. Parameter terpilih: `num_leaves=15`, `n_estimators=100`, `learning_rate=0.05`, `min_child_samples=3`, TF-IDF (1,2) `max_features=10000`, dan bobot kelas halus akar kuadrat invers frekuensi.

4. **Model 3 – Deep Learning Model: Multi-Head IndoBERT**

   `indobenchmark/indobert-base-p1` dengan *mean pooling*, *dropout* 0,3, dan 6 kepala klasifikasi (`Linear(768, 3)`), satu per aspek. Dilatih dengan AdamW, *warmup* dan *linear decay*, *mixed precision* (fp16), serta ***early stopping*** (minimal 10 dan maksimal 15 epoch, *patience* 3, dipantau dari Val Macro F1). Berhenti di epoch 13, checkpoint terbaik dipakai.

## Hasil Evaluasi (Test Set)

Evaluasi akhir dilakukan pada **1.224 sampel *test set*** dengan **Macro F1** (rata-rata 6 aspek) sebagai metrik utama. Ketiga model dievaluasi dengan skema yang sama di `notebooks/05_evaluation_comparison.ipynb`.

| Model | Accuracy | Macro F1 | Weighted F1 | F1 Negatif | Precision Neg. | Recall Neg. | Training Time | Inference Time |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **Logistic Regression (Tuned)** | 0.8832 | 0.7235 | 0.8843 | **0.4498** | 0.4307 | **0.4798** | 17 s *(tuning 142 s)* | 0.15 ms/ulasan (CPU) |
| **LightGBM ClassifierChain (Tuned)** | 0.9047 | 0.7258 | 0.9029 | 0.4143 | 0.4343 | 0.4041 | 62 s *(tuning 117 s)* | 0.62 ms/ulasan (CPU) |
| **Multi-Head IndoBERT (Final)** ⭐ | **0.9221** | **0.7489** | **0.9208** | 0.4405 | **0.5421** | 0.4027 | 414 s *(T4, 13 epoch)* | 0.87 ms (GPU) / 71 ms (CPU) |

* **Model Terbaik (berdasarkan angka):** **Multi-Head IndoBERT** memiliki Accuracy (`0,9221`), Macro F1 (`0,7489`), dan Weighted F1 (`0,9208`) tertinggi.
* **Keunggulan belum terbukti nyata:** selisih Macro F1 IndoBERT terhadap Logistic Regression (`+0,0256`, CI 95% `[-0,0009, +0,0520]`) dan terhadap LightGBM (`+0,0220`, CI 95% `[-0,0034, +0,0501]`) memuat nol pada *bootstrap* 1.000 resample, sehingga **tidak dapat dibedakan dari noise** pada test set ini.
* **Kelas negatif adalah kelemahan semua model:** F1 Negatif hanya 0,41 sampai 0,45. LightGBM tidak mendeteksi satu pun negatif pada `aspek_desain` dan `aspek_kenyamanan` (0 dari 25), sedangkan IndoBERT mendeteksi 1 dari 10 dan 2 dari 15.
* **Biaya:** IndoBERT berukuran 497,9 MB dan 71 ms/ulasan di CPU, sedangkan Logistic Regression hanya 0,9 MB dan 0,15 ms/ulasan. Bila sumber daya terbatas, Logistic Regression adalah pilihan paling efisien.
* **Target Macro F1 > 0,80 belum tercapai** oleh ketiga model. Tiga aspek (`bahan`, `ukuran`, `warna`) pada IndoBERT sudah di atas 0,79.

## Cara Menjalankan Aplikasi (Streamlit)

Aplikasi web interaktif (model **Multi-Head IndoBERT**, dengan opsi Logistic Regression) dapat diakses secara langsung melalui tautan berikut:

- **Akses Online:** [https://absa-fashion-shopee.streamlit.app/](https://absa-fashion-shopee.streamlit.app/) *(ganti dengan URL aplikasi setelah deploy)*

Untuk menjalankannya secara lokal (Python 3.10 atau lebih baru):

```bash
# 1. Clone repository
git clone https://github.com/<username>/absa-fashion-shopee.git
cd absa-fashion-shopee

# 2. Install dependensi aplikasi
pip install -r requirements.txt

# 3. (Opsional) Tentukan repositori model di Hugging Face
export HF_REPO="<username>/absa-indobert-fashion"   # Windows: set HF_REPO=...

# 4. Jalankan aplikasi Streamlit
streamlit run app.py
```

Bobot IndoBERT (±500 MB) tidak disimpan di GitHub. Aplikasi mengunduhnya otomatis dari Hugging Face saat pertama dijalankan, atau memakai folder lokal `model_final/` bila ada. Tab **Banyak ulasan** menerima CSV dengan kolom `ulasan` (contoh: `contoh_ulasan_uji.csv`).

## Struktur Repository

```
.
├── README.md
├── app.py                              # aplikasi Streamlit
├── requirements.txt
├── contoh_ulasan_uji.csv               # contoh CSV untuk uji coba aplikasi
├── .gitignore
├── docs/
│   ├── Laporan_Proyek_ML_LMOP.md       # laporan lengkap (Bab 1-12)
│   └── img/                            # grafik hasil evaluasi
└── notebooks/
    ├── 01_learning_problem_eda.ipynb
    ├── 02_data_preparation.ipynb
    ├── 03_model_design_baseline_ml.ipynb
    ├── 03_model_design_advanced_ml.ipynb
    ├── 04_tuning_baseline_ml.ipynb
    ├── 04_tuning_advanced_ml.ipynb
    ├── 04_deep_learning_design.ipynb
    ├── 04_deep_learning_optimization.ipynb
    └── 05_evaluation_comparison.ipynb
```

## Tujuan & Keterkaitan SDGs

* Mengolah dan membersihkan dataset ulasan fesyen Shopee agar siap dipakai tanpa *data leakage* (pembagian data dikunci, TF-IDF hanya di-*fit* pada data latih, test set dipakai sekali).
* Membangun, mengoptimasi, dan membandingkan performa **Logistic Regression**, **LightGBM + ClassifierChain**, dan **Multi-Head IndoBERT** dengan target **Macro F1 > 0,80** pada *test set*.
* Mendukung **SDG 8 – Decent Work and Economic Growth (Target 8.2)** secara terbatas: membantu pelaku UMKM fesyen memahami keluhan pelanggan per aspek untuk meningkatkan kualitas produk. Kontribusi ini belum diukur pada usaha nyata. Model masih berupa prototipe riset karena target Macro F1 belum tercapai, sehingga sebaiknya dipakai sebagai penyaring awal, bukan pengganti pembacaan ulasan.

> **Catatan Etika:** Dataset yang digunakan hanya memuat teks ulasan publik untuk keperluan akademik, tanpa mengumpulkan atau mengidentifikasi informasi pribadi pelanggan.