# LAPORAN PROYEK MACHINE LEARNING

## INFORMASI PROYEK

**Judul Proyek:** Analisis dan Klasifikasi Sentimen Berbasis Aspek pada Ulasan E-Commerce

**Identitas Kelompok:**

| Nama | NIM | Program Studi |
|-------|-----------|-----------------|
| Anggi Wahyu Saputra | 244311004 | Teknologi Rekayasa Perangkat Lunak |
| Kevin Rafael Suryatmoko | 244311017 | Teknologi Rekayasa Perangkat Lunak |

**Program Studi:** Teknologi Rekayasa Perangkat Lunak (TRPL)  
**Mata Kuliah:** Machine Learning / Pembelajaran Mesin  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** 2026/2027  
**Link GitHub Repository:** [Github](https://github.com/kevin2005-ux/uas-ml-absa-ecommerce)  
**Link Video Pembahasan:** [Video](https://drive.google.com/drive/folders/1Zggia78jFe9ovYM8VMsmgPLLNlzz152-?hl=id)  
**SDG yang Dipilih:** SDG 8 – Decent Work & Economic Growth  
**Target SDG yang Relevan:** Target 8.2 – Achieve higher levels of economic productivity through diversification, technological upgrading and innovation, including through a focus on high-value added and labour-intensive sectors

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang
Pelaku usaha mikro, kecil, dan menengah (UMKM) di sektor fesyen pada platform e-commerce (seperti Shopee) sering kali kewalahan menganalisis ribuan ulasan pelanggan yang masuk setiap harinya secara manual. Ulasan produk fesyen umumnya bersifat majemuk; di mana pelanggan dapat memuji satu karakteristik produk namun mengkritik bagian lainnya dalam satu kalimat yang sama (misalnya memuji warna produk tetapi mengeluhkan bahan yang tipis atau ukuran yang kekecilan). Analisis sentimen tradisional tingkat dokumen (*document-level*) yang hanya mengklasifikasikan ulasan menjadi positif atau negatif secara umum tidak cukup memberikan wawasan yang dapat langsung dieksekusi (*actionable insight*).

Oleh karena itu, diperlukan **Aspect-Based Sentiment Analysis (ABSA)** untuk mengekstraksi sentimen secara spesifik pada **6 aspek krusial produk fesyen**, yaitu **kualitas, bahan, ukuran, desain, warna, dan kenyamanan** (Liu, 2012). Dengan adanya sistem otomasi berbasis pemrosesan bahasa alami (*Natural Language Processing*), UMKM dapat mengetahui secara presisi area mana yang perlu segera diperbaiki—misalnya memperbaiki panduan ukuran (*size chart*) atau mengganti pemasok kain tanpa harus merombak desain model—guna menekan tingkat pengembalian barang (*return rate*) dan meningkatkan daya saing di pasar digital.

**Referensi:**
- Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Synthesis Lectures on Human Language Technologies.
- Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. Advances in Neural Information Processing Systems (NeurIPS).
- Wilie, B., et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. Proceedings of AACL-IJCNLP.

### 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Jawaban Anda |
|----------|--------------|
| **SDG yang dipilih** | Goal 8: Decent Work & Economic Growth |
| **Target SDG** | Target 8.2: Achieve higher levels of economic productivity through diversification, technological upgrading and innovation, including through a focus on high-value added and labour-intensive sectors |
| **Masalah nyata** | UMKM fesyen kesulitan memproses dan mengelompokkan ribuan ulasan pelanggan secara manual untuk menemukan penyebab spesifik keluhan (seperti ukuran tidak pas, kain panas, atau warna pudar), sehingga perbaikan kualitas produk sering salah sasaran. |
| **Peran ML** | Machine Learning dan Deep Learning (khususnya NLP) mampu membedah teks ulasan berbahasa Indonesia secara otomatis ke dalam kategori sentimen pada 6 aspek produk secara serentak (*multi-output*), menggantikan analisis manual. |
| **Indikator kontribusi** | Otomatisasi ini membantu UMKM mengambil keputusan perbaikan produk berbasis data (*data-driven decision*) dengan lebih cepat, mengurangi *return rate* maupun *churn rate* pelanggan, dan meningkatkan produktivitas penjualan. |
| **Pertimbangan etika** | Terdapat potensi bias dari ragam bahasa gaul (*slang*), singkatan e-commerce tidak baku, serta ketimpangan distribusi kelas (*class imbalance*) di mana keluhan negatif pada aspek tertentu berjumlah sangat sedikit. Privasi pelanggan tetap terjaga karena dataset menggunakan data publik yang sudah ter-anonimisasi. |

### 2.3 Ringkasan Alur Lifecycle Proyek
Proyek ini dimulai dengan mendefinisikan dataset ulasan produk fesyen Shopee berbahasa Indonesia dan merumuskannya sebagai tugas klasifikasi *multi-output multiclass* pada 6 aspek sekaligus **[L]**. Selanjutnya, dirancang tiga tingkatan model: **Multi-Output Logistic Regression** (*baseline*, `class_weight='balanced'`), **Tuned LightGBM + ClassifierChain** (*advanced ML*), dan **Multi-Head IndoBERT / BiLSTM** (*deep learning*) dengan mengekstraksi fitur teks menggunakan TF-IDF *unigram–bigram* serta representasi *contextual embedding* **[M]**. Model tersebut dioptimasi melalui pembobotan kelas (*class weighting*) dan *hyperparameter tuning* (*RandomizedSearchCV* pada baseline) **[O]**, kemudian dievaluasi kinerjanya menggunakan metrik **Macro F1-Score**, Precision, Recall, dan Accuracy **[P]**, guna menentukan arsitektur terbaik untuk sistem analitik UMKM.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements
1. Pelaku UMKM fesyen membutuhkan waktu yang sangat lama untuk membaca dan mengkategorikan keluhan pelanggan secara manual dari ribuan ulasan produk.
2. Analisis sentimen tingkat dokumen (*general sentiment*) gagal menangkap sentimen multidimensi yang kontras dalam satu ulasan (misal: *"warnanya cantik sesuai foto, tapi bahannya tipis menerawang dan ukuran kekecilan"*).
3. Dibutuhkan model *machine learning* yang tangguh terhadap ragam bahasa tidak baku (*slang* Shopee), struktur negasi, serta ketimpangan kelas ekstrem (*severe class imbalance*) pada aspek dengan ulasan negatif minoritas.

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Jawaban Anda |
|----------|--------------|
| **Target** | Klasifikasi teks (*Supervised Learning*) berbentuk **Multi-Output Multiclass Classification** untuk mendeteksi 3 polaritas sentimen (`Negatif`, `Netral`, `Positif`) secara serentak pada **6 aspek produk fesyen** (`aspek_kualitas`, `aspek_bahan`, `aspek_ukuran`, `aspek_desain`, `aspek_warna`, dan `aspek_kenyamanan`). |
| **Objective** | Mengoptimalkan *Weighted Cross-Entropy Loss* dan pembobotan kelas seimbang (`class_weight='balanced'`). Metrik keberhasilan utama adalah **Macro F1-Score** (untuk mengukur performa deteksi secara adil di tengah dominasi kelas `Netral`) serta *Accuracy* dan *Weighted F1*. |
| **Data** | Data teks ulasan publik produk fesyen Shopee berbahasa Indonesia dari Kaggle (`jareedhnnn/shopee-fashion-reviews-indonesian`, berkas `dataset_labeled_v6.xlsx`) berjumlah **6.158 baris mentah** yang menjadi **6.120 baris bersih** setelah *data cleaning*. Asumsi data adalah independen antar-ulasan dan representatif terhadap percakapan ulasan fesyen di *online marketplace*. |

### 3.3 Goals
1. Mengotomatisasi analisis sentimen pada 6 aspek produk fesyen untuk membantu UMKM mengambil keputusan bisnis dan perbaikan produk dengan lebih cepat (mendukung SDG 8.2).
2. Membandingkan performa pendekatan linear (*Logistic Regression* + TF-IDF), algoritma *Gradient Boosting* berantai (*LightGBM + ClassifierChain* + TF-IDF *Unigram–Bigram*), dan *Deep Learning* kontekstual (*Multi-Head IndoBERT / BiLSTM*) dalam menangani teks ulasan fesyen bahasa Indonesia.

### 3.4 Solution Approach  **[M]**

#### **Model 1 – Baseline Model**
**Multi-Output Logistic Regression (`class_weight='balanced'`) + TF-IDF**
Model ini dipilih sebagai *baseline* karena kesederhanaannya, sangat efisien secara komputasi, deterministik, serta mudah diinterpretasi melalui koefisien bobot kata per aspek. Penambahan parameter `class_weight='balanced'` diterapkan sebagai tolok ukur awal untuk menekan bias prediksi terhadap kelas mayoritas (`Netral`). Baseline ini juga di-*tuning* dengan `RandomizedSearchCV` untuk melihat batas atas performa model linear.

#### **Model 2 – Advanced / ML Model**
**Tuned LightGBM (`ClassifierChain`) + TF-IDF Unigram–Bigram `(1, 2)`**
LightGBM adalah varian *Gradient Boosting Decision Tree* yang sangat cepat dan efisien dalam menangani matriks fitur *sparse* berdimensi tinggi dari TF-IDF. Penggunaan fitur *unigram–bigram* membantu menangkap frasa negasi dua kata (seperti *"tidak luntur"* atau *"nggak kekecilan"*), sementara arsitektur **`ClassifierChain`** memodelkan korelasi berantai antar-aspek (seperti hubungan antara `bahan`, `kenyamanan`, dan `kualitas`) serta mampu menangkap interaksi non-linear dengan penyesuaian `min_child_samples=3` untuk kelas minoritas.

#### **Model 3 – Deep Learning Model (WAJIB)**
**Multi-Head IndoBERT (`indobert-base-p1`) / BiLSTM + Word Embedding**
Untuk dataset berupa teks (NLP), arsitektur berbasis *Transformer* (**Multi-Head IndoBERT** dengan 6 *classification head* paralel) maupun **BiLSTM** dipilih karena kemampuannya memahami konteks kalimat dan ketergantungan urutan kata (*contextual & sequential dependency*). Tidak seperti TF-IDF yang menghilangkan urutan kata dan mencampur sentimen pada kalimat majemuk, arsitektur *Deep Learning* mampu memisahkan sentimen positif dan negatif pada klausa yang berbeda dalam satu ulasan (misal: *"desain bagus tapi bahan panas"*) serta mengenali kedekatan makna kosakata keluhan yang jarang muncul.

---

## 4. DATA UNDERSTANDING  **[L]**
### 4.1 Informasi Dataset
**Sumber Dataset:**  
[Sebutkan sumber: Kaggle – Shopee Fashion Reviews (Indonesian) - gold_anotasi_manual.csv]

**Deskripsi Dataset:**
- Jumlah baris (rows): [349 baris data ulasan yang telah dianotasi secara manual (gold standard)]
- Jumlah kolom (columns/features): [10 kolom (row_id, urut, rating, ulasan, gold_kualitas, gold_bahan, gold_ukuran, gold_desain, gold_warna, gold_kenyamanan).]
- Tipe data: [Text & Tabular]
- Ukuran dataset: [54.9 kB (untuk file gold_anotasi_manual.csv; total keseluruhan repositori mencapai 2.11 MB yang terdiri dari 4 file).]
- Format file: [CSV]

> **Catatan:** Berkas `gold_anotasi_manual.csv` (349 baris) hanya dipakai untuk pemahaman data (EDA). Seluruh pemodelan memakai berkas utama **`dataset_labeled_v6.xlsx`** (6.158 baris mentah → 6.120 baris bersih, lihat Bab 5).

### 4.2 Deskripsi Fitur
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| row_id | Integer |Nomor indeks/ID unik baris dari dataset induk (rentang 22 hingga 6148). | 22, 55, 65 |
| urut |  Integer | Nomor urut sampel anotasi manual (1 hingga 350). | 163, 158, 278 |
| rating | Float | Skor penilaian bintang yang diberikan pembeli pada skala 1.0 hingga 5.0. | 5.0, 4.0, 1.0 |
| ulasan | String (Text) | Teks ulasan mentah pembeli terkait produk fashion Shopee (mencakup atribut terstruktur bawaan seperti Warna, Desain, Kenyamanan, dan komentar bebas). | "Warna:maroon Konsistensi:kualitas nya ga main2 Kenyamanan:sangat nyaman..." |
| gold_kualitas | Categorical | Label sentimen hasil anotasi manual untuk aspek kualitas produk (positif, negatif, netral, atau kosong jika aspek tidak dibahas). | positif, negatif, null |
| gold_bahan | Categorical | Label sentimen hasil anotasi manual untuk aspek bahan/material produk. | positif, negatif, null |
| gold_ukuran | Categorical | Label sentimen hasil anotasi manual untuk aspek ukuran (sizing) produk. |positif, negatif, null |
| gold_desain | Categorical | Label sentimen hasil anotasi manual untuk aspek desain/model produk. | positif, negatif, null |
| gold_warna | Categorical | Label sentimen hasil anotasi manual untuk aspek warna produk. | positif, negatif, null |
| gold_kenyamanan | Categorical | Label sentimen hasil anotasi manual untuk aspek kenyamanan saat dipakai.| positif, negatif, null |

### 4.3 Kondisi Data

- **Missing Values:** Pada kolom fitur utama (row_id, urut, rating, ulasan) tidak ditemukan nilai kosong (0%). Namun pada enam kolom label aspek (gold_kualitas, gold_bahan, gold_ukuran, gold_desain, gold_warna, gold_kenyamanan), terdapat proporsi nilai kosong (null) yang tinggi berkisar antara 51.86% hingga 79.08%. Kondisi ini bukan kerusakan data, melainkan karakteristik alami Aspect-Based Sentiment Analysis karena tidak semua pembeli membahas keenam aspek sekaligus dalam satu ulasan (nilai null menandakan aspek tersebut tidak disebutkan dalam ulasan).
- **Duplicate Data:** Ditemukan sebanyak 0 baris (0.00%) duplikasi teks pada kolom ulasan (dan 0 baris duplikat identik di seluruh kolom). Seluruh 349 baris data memiliki teks ulasan yang unik sehingga tidak memicu bias duplikasi pada pelatihan model.
- **Outliers:** Pada fitur numerik rating, nilai berada dalam rentang skala tetap 1.0 hingga 5.0 tanpa outlier numerik. Pada fitur teks ulasan, panjang ulasan berkisar antara 15 hingga 1030 karakter, dengan terdeteksi sebanyak 20 baris (5.73%) outlier panjang karakter berdasarkan metode IQR (ulasan yang sangat panjang karena merinci banyak atribut produk sekaligus).
- **Imbalanced Data:** Terjadi ketidakseimbangan kelas (class imbalance) yang signifikan baik pada fitur rating maupun pada setiap label aspek. Distribusi rating didominasi oleh skor tinggi (bintang 5.0), dan pada setiap kolom aspek (gold_*), label sentimen positif jauh lebih dominan dibandingkan negatif maupun netral. Pada dataset utama (data latih), kelas `Negatif` hanya 53–216 sampel per aspek dari 4.896 data latih.
- **Noise:** Ditemukan elemen noise khas ulasan e-commerce Indonesia, meliputi format teks terstruktur bawaan template Shopee (terdeteksi pada 174 baris atau 49.86% ulasan, seperti "Warna:maroon Desain:baguams..."), singkatan tidak baku ("ga main2", "standart"), salah ketik/typo ("baguams", "siller"), serta tanda baca berulang.
- **Data Quality Issues:** Selain tingginya nilai null pada aspek yang tidak dibahas, ditemukan variasi penulisan/kategori pada kolom label aspek di luar kelas utama (positif, negatif, netral) sehingga diperlukan tahapan standarisasi dan pembersihan label (label cleaning / mapping menjadi positif, negatif, netral) sebelum masuk ke tahap pemodelan.
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Data diasumsikan bersifat independent and identically distributed (i.i.d.). Untuk mencegah potensi data leakage, pembagian data dilakukan menggunakan *Stratified Train-Test Split* (rasio 80:20) berdasarkan label komposit 6 aspek, dan proses fitting ekstraksi fitur (TF-IDF Vectorizer) hanya dilakukan pada data latih (training set).

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.

#### Visualisasi 1: [Judul Visualisasi]
[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

#### Visualisasi 2: [Judul Visualisasi]

[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

#### Visualisasi 3: [Judul Visualisasi]

[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

---

## 5. DATA PREPARATION [L]

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data pada dataset ulasan produk fesyen e-commerce (`jareedhnnn/shopee-fashion-reviews-indonesian`, berkas `dataset_labeled_v6.xlsx`) sebelum masuk ke tahap pemodelan *Multi-Output Aspect-Based Sentiment Analysis* (ABSA) untuk 6 aspek sekaligus.

### 5.1 Data Cleaning

**Aktivitas:**
- Selecting main labeled dataset
- Handling missing values
- Removing duplicates
- Handling noise (template, simbol) & ulasan pendek

**Langkah-langkah data cleaning yang dilakukan:**
- **Dataset Selection:**
  - Dipilih berkas utama berlabel lengkap **`dataset_labeled_v6.xlsx`** (6.158 baris mentah), dimuat dengan `pd.read_excel`.
  - **Alasan:** Berkas `gold_anotasi_manual.csv` hanya berisi 349 sampel anotasi parsial sehingga tidak cukup untuk melatih tiga model.
- **Handling Missing Values:**
  - Baris dengan teks `ulasan` kosong dibuang menggunakan `dropna(subset=["ulasan"])`.
  - Nilai kosong pada 6 kolom target aspek **diisi `"netral"`** (`fillna("netral")`), karena kosong berarti aspek tidak dibahas dalam ulasan.
  - **Alasan:** Memastikan setiap sampel memiliki label lengkap pada seluruh 6 aspek agar perhitungan *loss* pemodelan *multi-output* valid, tanpa membuang ulasan yang hanya membahas sebagian aspek.
- **Removing Duplicates:**
  - Menghapus ulasan ganda dengan `drop_duplicates(subset=["ulasan"])` *sebelum* tahap pembagian data.
  - **Alasan:** Mencegah model menghafal ulasan *spam* dan menghindari kebocoran data (*data leakage*) antara data latih dan data uji.
- **Data Type Conversion:** Kolom `ulasan` dan 6 kolom target dikonversi ke tipe `str` agar proses pembersihan dan *mapping* label konsisten.
- **Handling Noise (Template, Simbol & Ulasan Pendek):**
  - Awalan template e-commerce (`harga`, `styling`, `tampilan`, `saran tampilan`, `kualitas`, `warna`, `bahan`, `ukuran`, `kenyamanan` diikuti tanda titik dua) dihapus dengan Regular Expression.
  - Ulasan yang hanya terdiri dari 1–2 kata dibuang (disimpan hanya ulasan dengan **minimal 3 kata**: `str.split().str.len() > 2`), termasuk ulasan yang menjadi kosong setelah pembersihan.
  - **Alasan:** Komentar yang terlalu singkat tidak memuat informasi aspek dan polaritas yang bermakna dan memicu *noise* pada bobot kosakata.

**Hasil cleaning:** 6.158 baris mentah → **6.120 baris bersih**, di antaranya **1.032 baris tanpa aspek** (seluruh 6 aspek bernilai `netral`).

### 5.2 Feature Engineering

**Aktivitas:**
- Multi-target aspect formulation (6 aspect sentiment columns)
- Feature extraction

**Langkah-langkah feature engineering yang dilakukan:**
- **Multi-Target Aspect Formulation (6 Aspek Produk Fesyen):**
  - Dataset telah dilengkapi anotasi sentimen eksplisit (`positif`, `negatif`, `netral`) untuk **6 aspek spesifik** (`aspek_kualitas`, `aspek_bahan`, `aspek_ukuran`, `aspek_desain`, `aspek_warna`, `aspek_kenyamanan`) yang diformulasikan sebagai target *Multi-Output Classification* sehingga satu ulasan diprediksi polaritasnya pada seluruh aspek secara serentak.
  - Fitur input `X` adalah kolom `ulasan_clean`; kolom metadata lain tidak dipakai agar tidak terjadi kebocoran label.
- **Feature Extraction (TF-IDF Unigram & Bigram):**
  - `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` dipakai sebagai *input* untuk Baseline Logistic Regression (dan LightGBM `ClassifierChain`). Bigram menangkap frasa negasi seperti *"tidak luntur"*, *"tidak panas"*, atau *"kurang rapi"*.
- **Feature Extraction (Contextual Subword Embedding):**
  - Khusus untuk arsitektur Deep Learning (**Multi-Head IndoBERT** `indobert-base-p1`), digunakan representasi *dense vector* kontekstual berdimensi 768 agar urutan kata dan struktur kalimat kontras antar-aspek tetap dipertahankan.

### 5.3 Data Transformation

**Untuk Data Text:**
- **Lowercasing:** Mengonversi seluruh teks ulasan menjadi huruf kecil.
- **Removing template prefix, punctuation, numbers & emoji:** Menghapus awalan template (lihat 5.1), lalu menghapus angka, tanda baca, dan emoji dengan `re.sub(r"[^a-z\s]", " ", text)` serta menormalisasi spasi berlebih.
- **Stopwords & Stemming:** Tidak diterapkan pada konfigurasi utama agar kata penentu negasi dan polaritas (*"tidak"*, *"nggak"*, *"kurang"*, *"bukan"*) tetap utuh.
- **Tokenization & Padding sequences:** Khusus untuk Deep Learning (IndoBERT), kalimat diubah menjadi `input_ids` dan `attention_mask` dengan panjang maksimum seragam (*padding*).

**Untuk Data Tabular:**
- **Encoding (Uniform Target Mapping):** Kategori pada seluruh 6 kolom target dipetakan menjadi `negatif -> 0`, `netral -> 1`, `positif -> 2` (setelah `strip()` dan `lower()`), menghasilkan matriks target berdimensi $(N \times 6)$.

### 5.4 Data Splitting

**Strategi pembagian data:**
Menggunakan *Stratified Split* dengan rasio **80:20** dari **6.120 sampel** bersih:
- **Training set:** 80% (**4.896** samples)
- **Test set:** 20% (**1.224** samples)
- **Random state:** `42` untuk reproducibility
- **Validasi:** *5-Fold Cross-Validation* (`KFold(n_splits=5, shuffle=True, random_state=42)`) dilakukan di dalam data latih, sehingga tidak diperlukan *validation set* terpisah untuk model machine learning.

**Alasan strategi splitting:**
- *Stratified split* memakai **label komposit 6 aspek** (gabungan label seluruh aspek menjadi satu string, `"_".join`) sebagai kolom stratifikasi, dengan mekanisme *fallback* tanpa stratifikasi bila ada kombinasi label yang muncul kurang dari 2 kali. Ini menjaga keterwakilan kelas minoritas pada data latih dan data uji.
- **Pencegahan Data Leakage:** `TfidfVectorizer.fit()` hanya diterapkan pada `X_train`; `X_test` hanya melalui `.transform()`. Pada *cross-validation*, TF-IDF dibungkus dalam `Pipeline` sehingga di-*fit* ulang di setiap *fold*.

### 5.5 Data Balancing (jika diperlukan)

**Teknik yang digunakan:**
- Class weights (`class_weight='balanced'`) & Weighted Cross-Entropy Loss

**Distribusi kelas pada data latih (4.896 sampel):**

| Aspek | Negatif (0) | Netral (1) | Positif (2) |
|-------|:-----------:|:----------:|:-----------:|
| `aspek_kualitas` | 141 | 3.899 | 856 |
| `aspek_bahan` | 142 | 3.298 | 1.456 |
| `aspek_ukuran` | 216 | 4.239 | 441 |
| `aspek_desain` | 53 | 3.222 | 1.621 |
| `aspek_warna` | 119 | 2.935 | 1.842 |
| `aspek_kenyamanan` | 63 | 2.932 | 1.901 |

**Penjelasan penggunaan data balancing:**
Data mengalami **ketimpangan kelas yang ekstrem (*severe class imbalance*)**: kelas `Netral` mendominasi (±60%–87% per aspek), sedangkan kelas `Negatif` hanya sekitar 1%–4,5%. *Oversampling* sintetik seperti SMOTE sengaja tidak dilakukan karena pembuatan sampel vektor TF-IDF sintetik secara bersamaan pada **6 target aspek** berisiko merusak korelasi semantik antar-aspek dan memicu *overfitting*. Penyeimbangan dilakukan dari dalam algoritma melalui `class_weight='balanced'` pada `MultiOutputClassifier(LogisticRegression(...))` (dan LightGBM), serta *Weighted Cross-Entropy Loss* pada Multi-Head IndoBERT.

### 5.6 Ringkasan Data Preparation

1. **Apa yang dilakukan**
   Memuat `dataset_labeled_v6.xlsx`, membuang ulasan kosong dan duplikat, mengisi label aspek kosong dengan `netral`, membersihkan template/simbol dengan Regex (mempertahankan kata negasi), membuang ulasan kurang dari 3 kata (hasil: 6.120 baris), meng-*encode* target ke `0/1/2`, membelah data *stratified* 80:20 (4.896 latih / 1.224 uji), mengekstrak TF-IDF *unigram-bigram* (hanya di-*fit* pada data latih), dan menerapkan `class_weight='balanced'`.
2. **Mengapa penting**
   Menghapus duplikat sebelum splitting mencegah *data leakage*. Mempertahankan kata negasi menjaga polaritas sentimen. Stratifikasi komposit dan pembobotan kelas mencegah model hanya menebak kelas mayoritas (`Netral`) dan mengabaikan keluhan (`Negatif`).
3. **Bagaimana implementasinya**
   Menggunakan `pandas` (`read_excel`, `dropna`, `fillna`, `drop_duplicates`), modul `re`, `train_test_split` (`test_size=0.2`, `random_state=42`, `stratify=label komposit`), `TfidfVectorizer` (`scikit-learn`), dan *tokenizer* `transformers` untuk IndoBERT.

---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model (Multi-Output Logistic Regression `class_weight='balanced'` + 5-Fold CV)

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** Multi-Output Logistic Regression berbobot kelas dengan 5-Fold Cross-Validation (`KFold` + `Pipeline` TF-IDF + `MultiOutputClassifier` + `LogisticRegression(class_weight='balanced')`)  
**Teori Singkat:**  
Logistic Regression merupakan model klasifikasi linear probabilistik yang menghitung kombinasi linear antara vektor fitur masukan (bobot TF-IDF *unigram* dan *bigram*) dengan matriks parameter bobot ($W$), lalu memetakannya ke distribusi probabilitas tiap kelas sentimen (`0: Negatif`, `1: Netral`, `2: Positif`) menggunakan fungsi *Softmax* (multinomial). Karena ada 6 target aspek, algoritma dibungkus dalam `MultiOutputClassifier` yang melatih 6 estimator Logistic Regression independen, masing-masing memprediksi satu aspek. Pelatihan dan validasi dijalankan dalam skema **5-Fold Cross-Validation** dengan `TfidfVectorizer` di dalam `Pipeline` sehingga kosakata dibentuk ulang di setiap *fold* tanpa kebocoran data.

**Alasan Pemilihan:**  
Dipilih sebagai *baseline* karena arsitekturnya sederhana, deterministik, efisien untuk dilatih berulang ($5 \text{ fold} \times 6 \text{ aspek} = 30 \text{ sub-model}$), dan interpretabel melalui koefisien bobot kata. Parameter `class_weight='balanced'` dipakai sejak awal agar baseline sudah memperhitungkan ketimpangan kelas.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Generalized Linear Model (klasifikasi linear multikelas *multi-output*).
- **Hypothesis space:** Himpunan *hyperplane* linear dalam ruang fitur TF-IDF berdimensi $d = 5.000$ (*unigram* + *bigram*) untuk masing-masing dari 6 aspek secara terpisah.
- **Inductive bias / asumsi:**
  1. Hubungan antara kemunculan kata/frasa (bobot TF-IDF) dan log-odds kelas sentimen bersifat aditif dan linear.
  2. Fitur kata dan *bigram* diasumsikan independen secara kondisional (*bag-of-ngrams*) tanpa struktur sintaksis kalimat.
  3. Keenam aspek diprediksi secara independen tanpa berbagi sinyal lintas aspek.
  4. Kesalahan pada kelas minoritas diberi penalti lebih besar lewat pembobotan kelas (`balanced`).
- **Implikasi terhadap dataset Anda:** Asumsi linear bekerja baik pada aspek dengan kata kunci eksplisit seperti `aspek_bahan` (Macro F1 uji 0,7890) dan `aspek_ukuran` (0,7645). Namun performa kelas `Negatif` pada `aspek_desain` (F1 0,2069) dan `aspek_kenyamanan` (F1 0,2105) masih rendah karena hanya ada 53 dan 63 sampel negatif pada data latih, sehingga model linear sulit memisahkan keluhan yang jarang muncul.

#### 6.1.3 Implementasi (Ringkas)  **[M]**

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline

def buat_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", MultiOutputClassifier(
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        )),
    ])

# 5-Fold Cross-Validation pada data latih (80%)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), 1):
    model = buat_pipeline()
    model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
    y_pred = model.predict(X_train.iloc[val_idx])

# Latih ulang pada seluruh data latih, evaluasi pada test set 20%
final_model = buat_pipeline().fit(X_train, y_train)
y_pred_test = final_model.predict(X_test)
```

**Output implementasi (baseline, belum tuning):**

*5-Fold Cross-Validation (data latih):*

| Fold | Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) | Waktu |
|:-----|:--------:|:--------:|:-----------:|:----------:|:----------:|:----------:|:-----:|
| 1 | 0.8733 | 0.6920 | 0.8739 | 0.3797 | 0.9153 | 0.7810 | 8.19s |
| 2 | 0.8788 | 0.7148 | 0.8791 | 0.4419 | 0.9200 | 0.7825 | 9.13s |
| 3 | 0.8781 | 0.7079 | 0.8794 | 0.4082 | 0.9162 | 0.7994 | 7.17s |
| 4 | 0.8783 | 0.7092 | 0.8801 | 0.4183 | 0.9171 | 0.7923 | 5.12s |
| 5 | 0.8745 | 0.6978 | 0.8765 | 0.3905 | 0.9148 | 0.7882 | 4.39s |
| **Rata-rata** | **0.8766 (±0.0022)** | **0.7044 (±0.0083)** | **0.8778 (±0.0023)** | **0.4077 (±0.0217)** | **0.9167 (±0.0018)** | **0.7887 (±0.0067)** | 34.64s |

*Evaluasi Test Set (20% hold-out, rata-rata 6 aspek):*

| Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) |
|:--------:|:--------:|:-----------:|:----------:|:----------:|:----------:|
| 0.8757 | 0.7155 | 0.8780 | 0.4408 | 0.9170 | 0.7886 |

*Rincian per aspek (Test Set 20%):*

| Aspek | Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) |
|:------|:--------:|:--------:|:-----------:|:----------:|:----------:|:----------:|
| `aspek_kualitas` | 0.8873 | 0.7344 | 0.8929 | 0.4954 | 0.9344 | 0.7733 |
| `aspek_bahan` | 0.8840 | 0.7890 | 0.8831 | 0.6250 | 0.9213 | 0.8206 |
| `aspek_ukuran` | 0.9167 | 0.7645 | 0.9203 | 0.6308 | 0.9651 | 0.6975 |
| `aspek_desain` | 0.8448 | 0.6232 | 0.8473 | 0.2069 | 0.8892 | 0.7734 |
| `aspek_warna` | 0.8562 | 0.7345 | 0.8577 | 0.4762 | 0.8907 | 0.8366 |
| `aspek_kenyamanan` | 0.8652 | 0.6475 | 0.8669 | 0.2105 | 0.9014 | 0.8305 |

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:**  
*Weighted Multinomial Cross-Entropy Loss* (`class_weight='balanced'`) dengan penalti regularisasi **L2 (Ridge)**:
$$\mathcal{L}(W) = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \sum_{c=0}^{2} y_{i,c} \log(\hat{p}_{i,c}) + \frac{1}{2C} \Vert{}W\Vert{}_2^2$$

**Parameter baseline (sebelum tuning):**
```text
- validation scheme         : KFold (n_splits=5, shuffle=True, random_state=42)
- max_features (TF-IDF)     : 5000
- ngram_range (TF-IDF)      : (1, 2)
- C (inverse regularization): 1.0 (default)
- penalty                   : 'l2'
- class_weight              : 'balanced'
- max_iter                  : 1000
- random_state              : 42
```

**Hyperparameter Tuning (RandomizedSearchCV):**
- Metode: `RandomizedSearchCV` (`n_iter=20`, 5-fold CV, total **100 fit**, `n_jobs=-1`, `random_state=42`) dengan skor **rata-rata Macro F1 lintas 6 aspek**.
- Search space:
```text
tfidf__max_features        : [5000, 10000, 20000, 30000]
tfidf__ngram_range         : [(1, 1), (1, 2), (1, 3)]
tfidf__min_df              : [1, 2, 3, 5]
tfidf__sublinear_tf        : [True, False]
clf__estimator__C          : [0.1, 0.3, 1, 3, 10, 30]
clf__estimator__class_weight: ['balanced', None]
```
- Waktu tuning dan parameter terpilih ditampilkan pada **output akhir** di Bab 6.1.5.

#### 6.1.5 Hasil (Model Tuned)  **[O → P]**

Seluruh hasil di bagian ini adalah model **setelah tuning**. Hasil sebelum tuning ada pada output implementasi di Bab 6.1.3, dan perbandingan keduanya ada di Bab 7.2.1 dan 7.3.

**a) Model tuned — 5-Fold CV (data latih):**

| Fold | Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) | Waktu |
|:-----|:--------:|:--------:|:-----------:|:----------:|:----------:|:----------:|:-----:|
| 1 | 0.8818 | 0.6990 | 0.8806 | 0.3808 | 0.9204 | 0.7958 | 5.01s |
| 2 | 0.8851 | 0.7105 | 0.8839 | 0.4153 | 0.9252 | 0.7911 | 8.36s |
| 3 | 0.8844 | 0.7123 | 0.8842 | 0.4081 | 0.9203 | 0.8086 | 4.42s |
| 4 | 0.8836 | 0.7128 | 0.8844 | 0.4185 | 0.9208 | 0.7990 | 8.45s |
| 5 | 0.8793 | 0.7005 | 0.8796 | 0.3936 | 0.9183 | 0.7896 | 6.39s |
| **Rata-rata** | **0.8828 (±0.0021)** | **0.7070 (±0.0060)** | **0.8825 (±0.0020)** | **0.4033 (±0.0141)** | **0.9210 (±0.0023)** | **0.7968 (±0.0068)** | 33.02s |

**b) Model tuned — Test Set (20% hold-out, rata-rata 6 aspek):**

| Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) |
|:--------:|:--------:|:-----------:|:----------:|:----------:|:----------:|
| 0.8843 | 0.7277 | 0.8853 | 0.4618 | 0.9235 | 0.7978 |

**c) Model tuned — rincian per aspek (Test Set 20%):**

| Aspek | Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) |
|:------|:--------:|:--------:|:-----------:|:----------:|:----------:|:----------:|
| `aspek_kualitas` | 0.8995 | 0.7678 | 0.9025 | 0.5833 | 0.9419 | 0.7783 |
| `aspek_bahan` | 0.8889 | 0.7923 | 0.8880 | 0.6230 | 0.9247 | 0.8292 |
| `aspek_ukuran` | 0.9240 | 0.7733 | 0.9266 | 0.6349 | 0.9702 | 0.7148 |
| `aspek_desain` | 0.8513 | 0.6515 | 0.8518 | 0.2857 | 0.8943 | 0.7746 |
| `aspek_warna` | 0.8619 | 0.7348 | 0.8623 | 0.4675 | 0.8970 | 0.8398 |
| `aspek_kenyamanan` | 0.8799 | 0.6464 | 0.8806 | 0.1765 | 0.9126 | 0.8500 |

**Analisis singkat:**
- Skor test (Accuracy 0,8843; Macro F1 0,7277) tidak lebih rendah dari skor CV (0,8828; 0,7070), sehingga model tuned tidak menunjukkan tanda *overfitting* maupun *data leakage*.
- Seluruh *fold* stabil: simpangan baku Accuracy ±0,0021 dan Macro F1 ±0,0060. Simpangan terbesar ada pada F1 Negatif (±0,0141) karena contoh negatif sedikit.
- Aspek `aspek_desain` dan `aspek_kenyamanan` tetap lemah pada kelas `Negatif` (F1 0,2857 dan 0,1765). Sampel negatifnya hanya 53 dan 63 pada data latih, dan sekitar 10 dan 15 pada test set, sehingga F1 kelas ini sangat berisik. Ini menjadi motivasi Model 2 dan Model 3.

**Output akhir — hyperparameter terpilih:**
```text
=== Hyperparameter Tuning (20 kandidat x 5 fold) ===
Fitting 5 folds for each of 20 candidates, totalling 100 fits

Waktu tuning: 142.28s

--- Parameter Terbaik (Macro F1 CV: 0.7070 ± 0.0060) ---
tfidf__sublinear_tf          : True
tfidf__ngram_range           : (1, 2)
tfidf__min_df                : 2
tfidf__max_features          : 5000
clf__estimator__class_weight : balanced
clf__estimator__C            : 3
```

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** [LightGBM (LGBMClassifier) dengan ClassifierChain + TF-IDF Unigram–Bigram (1, 2) + Bobot Kelas Terukur (5-Fold CV)]  
**Teori Singkat:**  
[LightGBM (Light Gradient Boosting Machine) membangun ensemble pohon keputusan secara boosting (memperbaiki residual/gradien kesalahan prediksi secara bertahap) dengan strategi pertumbuhan leaf-wise (memecah daun dengan gain terbesar) dan histogram-based splitting. Melalui pendekatan rantai klasifikasi (ClassifierChain), prediksi pada aspek sebelumnya dimanfaatkan sebagai informasi tambahan untuk memprediksi aspek berikutnya sehingga korelasi antar-aspek ulasan produk fashion dapat diperhitungkan.]

**Alasan Pemilihan:**  
[Cepat diproses dan memakai fitur TF-IDF unigram–bigram (1, 2) sehingga frasa dua kata seperti "tidak luntur" atau "nggak kekecilan" bisa dikenali, sekaligus menangkap pola non-linear.]

**Keunggulan:**
- [Cepat dilatih dan efisien untuk data berdimensi besar.]
- [Menangkap hubungan non-linear serta frasa dua kata (bigram).]
- [Bisa memanfaatkan kaitan antar-aspek lewat ClassifierChain dan mengatur min_child_samples untuk kelas minoritas.]

**Kelemahan:**
- [Cenderung mudah overfitting pada data latih bila kedalaman/jumlah daun dan learning rate tidak dikontrol dengan baik.]
- [Urutan rantai aspek dapat memengaruhi hasil prediksi aspek berikutnya.]
- [Membutuhkan tuning hiperparameter agar performa kelas minoritas (Negatif) tetap optimal.]

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** [Gradient Boosted Decision Trees (leaf-wise) dengan skema rantai (ClassifierChain, order="random") untuk 6 aspek pada target_cols (aspek_kualitas, aspek_bahan, aspek_ukuran, aspek_desain, aspek_warna, aspek_kenyamanan).]
- **Hypothesis space:** [Gabungan aturan keputusan bertingkat (piecewise) dari banyak pohon pada fitur TF-IDF (1, 2) dan prediksi aspek sebelumnya.]
- **Inductive bias / asumsi:** [Kesalahan dapat ditekan bertahap lewat aturan ambang (split) fitur, frasa dua kata memberi makna lebih jelas dibanding satu kata saja, dan urutan aspek membawa informasi tambahan.]
- **Perbandingan dengan baseline:** [Lebih fleksibel dari Logistic Regression unigram independen karena mampu membaca frasa dua kata, pola non-linear, dan hubungan antar-aspek.]

#### 6.2.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.model_selection import KFold, ParameterSampler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import ClassifierChain
from lightgbm import LGBMClassifier

# 1. Pencarian kandidat parameter (ParameterSampler, n_iter=3) & evaluasi 5-Fold CV
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tr_raw), start=1):
    vec_f = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
    X_f_tr_vec = vec_f.fit_transform(X_tr_raw.iloc[tr_idx])
    X_f_va_vec = vec_f.transform(X_tr_raw.iloc[va_idx])

    cw_f = compute_smoothed_weights(y_tr_arr[tr_idx])
    chain_f = build_lgb_chain(best_params, cw_f)
    chain_f.fit(X_f_tr_vec, y_tr_arr[tr_idx])
    y_f_pred = chain_f.predict(X_f_va_vec)

# 2. Fit penuh pada data train & evaluasi pada test set (20% hold-out)
tfidf_full = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
X_tr_full_vec = tfidf_full.fit_transform(X_tr_raw)
X_te_full_vec = tfidf_full.transform(X_te_raw)

cw_full = compute_smoothed_weights(y_tr_arr)
best_advanced_model = build_lgb_chain(best_params, cw_full)
best_advanced_model.fit(X_tr_full_vec, y_tr_arr)
y_te_pred = best_advanced_model.predict(X_te_full_vec)
```

**Output implementasi (LightGBM + ClassifierChain, sesudah tuning):**

*5-Fold Cross-Validation (data latih):*

| Fold | Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) | Waktu |
|:-----|:---------|:---------|:------------|:-----------|:-----------|:-----------|:------|
| 1 | 0.9075 | 0.7387 | 0.9052 | 0.4380 | 0.9403 | 0.8379 | 26.83s |
| 2 | 0.9082 | 0.7413 | 0.9060 | 0.4522 | 0.9412 | 0.8305 | 26.87s |
| 3 | 0.9070 | 0.7394 | 0.9053 | 0.4428 | 0.9393 | 0.8361 | 26.28s |
| 4 | 0.9006 | 0.7378 | 0.8989 | 0.4601 | 0.9348 | 0.8185 | 26.95s |
| 5 | 0.9035 | 0.7035 | 0.9011 | 0.3487 | 0.9379 | 0.8239 | 26.13s |
| **Rata-rata** | **0.9054 (±0.0032)** | **0.7321 (±0.0161)** | **0.9033** | **0.4284 (±0.0454)** | **0.9387** | **0.8294** | **133.38s** |

*Evaluasi Test Set (20% hold-out — model hasil tuning):*

| Accuracy | Macro F1 | Weighted F1 | F1 Neg (0) | F1 Neu (1) | F1 Pos (2) | Waktu |
|:---------|:---------|:------------|:-----------|:-----------|:-----------|:------|
| 0.9067 | 0.7288 | 0.9048 | 0.4183 | 0.9403 | 0.8279 | 35.56s |

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
```
- n_estimators: 200 (sebelum tuning) / 100 (hasil tuning)
- learning_rate: 0.05 (sebelum tuning) / 0.05 (hasil tuning)
- num_leaves: 31 (sebelum tuning) / 15 (hasil tuning)
- min_child_samples: 3 (sebelum tuning) / 3 (hasil tuning)
- class_weight: bobot terukur (smoothed_weights berbasis akar kuadrat invers frekuensi kelas [0, 1, 2] pada data latih tiap fold maupun full train)
- random_state: 42
```

**Hyperparameter Tuning (WAJIB minimal 1 metode sederhana):**
- Metode: [ParameterSampler (random search, n_iter=3) untuk memilih kandidat terbaik berdasarkan Macro F1, dilanjutkan validasi 5-Fold Cross-Validation (KFold(n_splits=5, shuffle=True, random_state=42)) dan evaluasi akhir pada Test Set (20% hold-out).]
- Search space: [n_estimators: [100, 200], learning_rate: [0.05, 0.1], num_leaves: [15, 31], min_child_samples: [3, 5]]
- Skema validasi: [Split validasi internal dari data latih (80% train / 20% val internal) saat seleksi 3 kandidat (116,52s), lalu diverifikasi dengan 5-Fold Cross-Validation pada seluruh data latih (80% split Bab 5) dan diuji pada Test Set (20% hold-out).]
- Best parameters: [{'num_leaves': 15, 'n_estimators': 100, 'min_child_samples': 3, 'learning_rate': 0.05} (waktu tuning 116,52s)]
- Skor validasi sebelum vs sesudah tuning: [Mean Accuracy: 0.9035 (±0.0055) → 0.9054 (±0.0032), Mean Macro F1: 0.7110 (±0.0143) → 0.7321 (±0.0161), Mean Weighted F1: 0.9003 → 0.9033, Mean F1 Negatif (0): 0.3682 (±0.0358) → 0.4284 (±0.0454). Skor Test Set (20% Hold-out — Model Hasil Tuning): Accuracy 0.9067, Macro F1 0.7288, Weighted F1 0.9048, F1 Negatif (0) 0.4183, F1 Netral (1) 0.9403, dan F1 Positif (2) 0.8279 (35,56s).]

#### 6.2.5 Kontrol Overfitting  **[O]**
[Overfitting ditekan dengan membatasi jumlah daun pohon (num_leaves=15), mengatur jumlah minimal sampel di tiap daun (min_child_samples=5), memakai learning rate yang terkendali (0.1), menjaga kata negasi saat preprocessing (preprocess_text), serta melakukan fit TF-IDF (ngram_range=(1, 2), max_features=10000) dan penghitungan bobot kelas hanya pada data latih di tiap fold maupun saat pelatihan penuh.]

#### 6.2.6 Hasil Model  **[O → P]**
Pada evaluasi **5-Fold Cross-Validation** (Sebelum Tuning: `433.06s`; Sesudah Tuning: `133.38s`) dan **Test Set 20% Hold-out** (`35.56s`), diperoleh hasil lengkap sebagai berikut:

| Tahap / Fold Evaluasi | Accuracy | Macro F1 | Weighted F1 | F1 Negatif (0) | F1 Netral (1) | F1 Positif (2) | Waktu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sebelum Tuning — Fold 1** | `0.9053` | `0.7084` | `0.9012` | `0.3507` | `0.9378` | `0.8368` | `86.59s` |
| **Sebelum Tuning — Fold 2** | `0.9050` | `0.7261` | `0.9020` | `0.4163` | `0.9386` | `0.8235` | `87.33s` |
| **Sebelum Tuning — Fold 3** | `0.9110` | `0.7219` | `0.9081` | `0.3764` | `0.9413` | `0.8479` | `84.34s` |
| **Sebelum Tuning — Fold 4** | `0.8990` | `0.7092` | `0.8959` | `0.3780` | `0.9334` | `0.8161` | `89.25s` |
| **Sebelum Tuning — Fold 5** | `0.8972` | `0.6895` | `0.8941` | `0.3198` | `0.9322` | `0.8165` | `85.31s` |
| **Rata-rata 5-Fold (Sebelum Tuning)** | **`0.9035 (±0.0055)`** | **`0.7110 (±0.0143)`** | **`0.9003`** | **`0.3682 (±0.0358)`** | **`0.9367`** | **`0.8282`** | `433.06s` |
| **Sesudah Tuning — Fold 1** | `0.9075` | `0.7387` | `0.9052` | `0.4380` | `0.9403` | `0.8379` | `26.83s` |
| **Sesudah Tuning — Fold 2** | `0.9082` | `0.7413` | `0.9060` | `0.4522` | `0.9412` | `0.8305` | `26.87s` |
| **Sesudah Tuning — Fold 3** | `0.9070` | `0.7394` | `0.9053` | `0.4428` | `0.9393` | `0.8361` | `26.28s` |
| **Sesudah Tuning — Fold 4** | `0.9006` | `0.7378` | `0.8989` | `0.4601` | `0.9348` | `0.8185` | `26.95s` |
| **Sesudah Tuning — Fold 5** | `0.9035` | `0.7035` | `0.9011` | `0.3487` | `0.9379` | `0.8239` | `26.13s` |
| **Rata-rata 5-Fold (Sesudah Tuning)** | **`0.9054 (±0.0032)`** | **`0.7321 (±0.0161)`** | **`0.9033`** | **`0.4284 (±0.0454)`** | **`0.9387`** | **`0.8294`** | `133.38s` |
| **Test Set (20% Hold-out — Tuned)** | **`0.9067`** | **`0.7288`** | **`0.9048`** | **`0.4183`** | **`0.9403`** | **`0.8279`** | `35.56s` |

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)
 
#### 6.3.1 Deskripsi Model  **[M]**
 
**Nama Model:** [Multi-Head IndoBERT (indobenchmark/indobert-base-p1)]
 
** (Centang) Jenis Deep Learning: **
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [x] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender
 
**Alasan Pemilihan:**  
[Model NLP berbasis Transformer (indobert-base-p1) memahami konteks kata berdasarkan perhatian (self-attention) pada seluruh kalimat bahasa Indonesia, sehingga lebih akurat membaca frasa sehari-hari, negasi, maupun sentimen campuran antar-aspek pada ulasan fashion.]
 
#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**
 
**Inductive bias arsitektur:** [IndoBERT (12 lapisan Transformer encoder, 12 attention heads, ukuran tersembunyi 768) menangkap hubungan kontekstual antar-token dalam kalimat bahasa Indonesia, lalu dirangkum melalui attention-masked mean pooling dan diproyeksikan ke 6 classification head (Linear(768, 3) per aspek).]  
**Hypothesis space:** [Ruang representasi deep transformer berlapis yang memetakan urutan token ulasan ke logit 3 kelas (Negatif, Netral, Positif) untuk masing-masing dari 6 aspek.]
 
**Deskripsi Layer:**
| Urutan | Layer / Komponen | Konfigurasi / Output Shape | Keterangan |
| :--- | :--- | :--- | :--- |
| `1` | **Input Layer** | `(batch_size, 128)` | `input_ids` dan `attention_mask` (`max_len=128`) |
| `2` | **Backbone Teks** | `BertModel` (`indobert-base-p1`, hidden `768`, 12 layer) | Ekstraksi representasi kontekstual bahasa Indonesia |
| `3` | **Pooling** | *Attention-masked Mean Pooling* `(batch_size, 768)` | Merangkum vektor token aktif menjadi 1 vektor kalimat |
| `4` | **Dropout** | `Dropout(p=0.3)` | Mengurangi *overfitting* sebelum lapisan klasifikasi |
| `5` | **Output Head (6 Aspek)** | `ModuleList` (`6 x Linear(768, 3)`) → `(batch_size, 6, 3)` | Logit 3 kelas sentimen untuk 6 aspek |
 
```
Total parameters: 124,455,186
Trainable parameters: 124,455,186
```
 
#### 6.3.3 Input & Preprocessing Khusus  **[M]**
 
**Input shape:** `(N, 128)` untuk `input_ids` dan `attention_mask` (padding dan *truncation* hingga `max_len=128`). Saat training, padding dipotong per batch sampai panjang token terpanjang di batch itu. Hasilnya identik karena padding di-*mask*, tetapi lebih cepat.
**Preprocessing khusus untuk DL:**
- Tokenisasi dengan `AutoTokenizer` dari `indobenchmark/indobert-base-p1` pada kolom `ulasan_clean` (hasil preprocessing Bab 5.3), dengan label kelas 0, 1, 2 untuk 6 aspek.
- Pembagian data: **Train 4.406**, **Validation 490** (10% dari data latih 80%), dan **Test 1.224** (20%, identik dengan baseline dan LightGBM sehingga perbandingan adil).
- Panjang token pada data latih rata-rata 16,8, persentil ke-95 sebesar 39, dan maksimum 128. Praktis tidak ada ulasan yang terpotong (0,0% setelah pembulatan), jadi `max_len=128` lebih dari cukup.
 
Jumlah label **Negatif** per aspek:
 
| Aspek | Train | Validation | Test |
|:------|:-----:|:----------:|:----:|
| `aspek_kualitas` | 126 | 15 | 39 |
| `aspek_bahan` | 132 | 10 | 33 |
| `aspek_ukuran` | 189 | 27 | 60 |
| `aspek_desain` | 51 | 2 | 10 |
| `aspek_warna` | 106 | 13 | 36 |
| `aspek_kenyamanan` | 59 | 4 | 15 |
 
> Validation set hanya memuat 2 contoh negatif untuk `aspek_desain` dan 4 untuk `aspek_kenyamanan`. F1 negatif di validasi untuk dua aspek ini hampir tidak informatif, sehingga pemilihan checkpoint berdasarkan Val Macro F1 cukup berisik.
 
#### 6.3.4 Optimization: Konfigurasi Training  **[O]**
 
**Training Configuration (model terpilih: Exp-1):**
```
- Optimizer: AdamW (weight_decay=0.01)
- Learning rate: 2e-5 dengan linear warmup (10% langkah) + linear decay
- Loss function: rata-rata Cross-Entropy Loss di atas 6 aspek (nn.CrossEntropyLoss(), tanpa bobot kelas)
- Metrics: accuracy, macro_f1, F1 kelas negatif
- Batch size: 16
- Epochs: maksimal 15 (jadwal learning rate dihitung dari 15), minimal 10 sebelum early stopping boleh berhenti
- Validation split: Validation Set (490 sampel)
- Callbacks: early stopping (monitor Val Macro F1, patience=3, min_delta=0.001, minimal 10 epoch)
             dan penyimpanan best checkpoint berdasarkan Val Macro F1
- Regularisasi: Dropout(p=0.3) sebelum head, weight_decay=0.01, gradient clipping (max_norm=1.0)
- Presisi: mixed precision fp16 (torch.autocast + GradScaler)
- Seed: 42
```
 
**Eksperimen optimasi (3 konfigurasi dibandingkan):**
 
| Eksperimen | Learning Rate | Batch Size | Regularisasi | Best Epoch | Epoch Berhenti | Val Loss | Val Metric |
|------------|:-------------:|:----------:|--------------|:----------:|:--------------:|:--------:|------------|
| **Exp-1 (terpilih)** | 2e-5 | 16 | Dropout(0.3), weight_decay=0.01, grad clip 1.0, tanpa bobot kelas | 10 | 13/15 (early stop) | 0.3163 | Macro F1: 0.7662 / Acc: 0.9276 / F1 Neg: 0.4729 |
| Exp-2 | 3e-5 | 32 | Dropout(0.3), weight_decay=0.01, grad clip 1.0, tanpa bobot kelas | 10 | 13/15 (early stop) | 0.3228 | Macro F1: 0.7474 / Acc: 0.9235 / F1 Neg: 0.4242 |
| Exp-3 | 2e-5 | 16 | Dropout(0.3), weight_decay=0.01, grad clip 1.0, bobot kelas akar | 4 | 10/15 (early stop) | 0.3299 | Macro F1: 0.7535 / Acc: 0.9235 / F1 Neg: 0.4400 |
 
- Model dipilih dari **Val Macro F1** pada validation set. Test set tidak dipakai untuk memilih konfigurasi. Val Loss Exp-3 tidak sebanding dengan dua lainnya karena memakai bobot kelas.
- Selisih Val Macro F1 antar-eksperimen hanya sekitar 0,019 atau kurang, pada 490 sampel dengan sedikit contoh negatif. Pemilihan Exp-1 masuk akal, tetapi ini bukan bukti bahwa konfigurasinya jauh lebih baik.
- Exp-3 (bobot kelas) mencapai puncaknya lebih cepat (epoch 3 sampai 4) tetapi tidak melampaui Exp-1. Exp-2 lebih cepat per epoch (sekitar 19 detik dibanding 32 detik) dengan skor sedikit lebih rendah.
 
#### 6.3.5 Implementasi (Ringkas)  **[M + O]**
 
**Framework:** PyTorch
```python
import torch
import torch.nn as nn
from transformers import AutoModel, get_linear_schedule_with_warmup
 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
class MultiHeadIndoBERT(nn.Module):
    def __init__(self, model_name="indobenchmark/indobert-base-p1", num_aspects=6, num_classes=3, dropout_rate=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout_rate)
        self.heads = nn.ModuleList([nn.Linear(hidden_size, num_classes) for _ in range(num_aspects)])
 
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        pooled = torch.sum(outputs.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        dropped = self.dropout(pooled)
        return torch.stack([head(dropped) for head in self.heads], dim=1)
 
MAX_EPOCHS, MIN_EPOCHS, PATIENCE, MIN_DELTA = 15, 10, 3, 0.001
 
model = MultiHeadIndoBERT(dropout_rate=0.3).to(device)
criterion = [nn.CrossEntropyLoss() for _ in range(6)]          # satu loss per aspek, lalu dirata-ratakan
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
total_steps = len(train_loader) * MAX_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
scaler = torch.amp.GradScaler("cuda")
 
best_f1, no_improve = -1.0, 0
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    for ids, mask, labels in train_loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(ids, mask)                           # (batch, 6, 3)
        loss = sum(criterion[i](logits[:, i].float(), labels[:, i]) for i in range(6)) / 6
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); scheduler.step()
 
    val_macro_f1 = evaluate(model, val_loader)["macro_f1"]      # rata-rata Macro F1 6 aspek
    if val_macro_f1 > best_f1 + MIN_DELTA:                      # best checkpoint
        best_f1, no_improve = val_macro_f1, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        no_improve += 1
    if epoch >= MIN_EPOCHS and no_improve >= PATIENCE:          # early stopping
        break
```
 
#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**
 
**Training Time:**
Exp-1: 414 detik (13 epoch, sekitar 32 detik/epoch). Exp-2: 251 detik (13 epoch, sekitar 19 detik/epoch). Exp-3: 295 detik (10 epoch, sekitar 30 detik/epoch). Total ketiga eksperimen 16,0 menit.
 
**Computational Resource:**
Google Colab, GPU Tesla T4 dengan *mixed precision* (fp16). Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), Transformers 5.24.0. Memori GPU puncak 2,87 GB (Exp-1), 3,63 GB (Exp-2), dan 2,88 GB (Exp-3).
 
**Training History (Exp-1, model terpilih):**
 
| Epoch | Train Loss | Val Loss | Val Acc | Val Macro F1 | Val F1 Neg |
|:-----:|:----------:|:--------:|:-------:|:------------:|:----------:|
| 1 | 0.5916 | 0.3526 | 0.8622 | 0.5427 | 0.0312 |
| 2 | 0.2935 | 0.2548 | 0.9109 | 0.7044 | 0.3448 |
| 3 | 0.2081 | 0.2503 | 0.9143 | 0.7093 | 0.3526 |
| 4 | 0.1473 | **0.2277** | 0.9289 | 0.7322 | 0.3683 |
| 5 | 0.1022 | 0.2577 | 0.9248 | 0.7421 | 0.4088 |
| 6 | 0.0686 | 0.2731 | 0.9218 | 0.7570 | 0.4574 |
| 7 | 0.0459 | 0.2910 | 0.9228 | 0.7488 | 0.4359 |
| 8 | 0.0307 | 0.3117 | 0.9259 | 0.7531 | 0.4388 |
| 9 | 0.0225 | 0.3202 | 0.9262 | 0.7456 | 0.4133 |
| **10** | 0.0156 | 0.3163 | 0.9276 | **0.7662** | 0.4729 |
| 11 | 0.0102 | 0.3349 | 0.9255 | 0.7383 | 0.3965 |
| 12 | 0.0085 | 0.3379 | 0.9255 | 0.7426 | 0.4072 |
| 13 | 0.0066 | 0.3447 | 0.9262 | 0.7494 | 0.4256 |
 
Early stopping terpicu di epoch 13 (Val Macro F1 tidak membaik 3 epoch berturut-turut sejak epoch 10). Bobot yang dipakai adalah bobot epoch 10. Riwayat lengkap Exp-2 dan Exp-3 ada di `training_history_all.csv`.
 
**Visualisasi (WAJIB):**
 
![Training & Validation Loss dan metrik validasi Exp-1](img/training_curves_best.png)
 
![Kurva seluruh eksperimen](img/training_curves_all.png)
 
![Perbandingan Val Macro F1 antar-eksperimen](img/val_macro_f1_comparison.png)
 
**Analisis Training:**
- Apakah model mengalami overfitting? Ya, terlihat pada loss. Val Loss terendah di epoch 4 (0,2277), lalu naik menjadi 0,3447 di epoch 13 (naik sekitar 51%) sementara Train Loss turun ke 0,0066. Namun Val Accuracy (0,92 sampai 0,93) dan Val Macro F1 tidak ikut turun. Kenaikan loss di sini lebih mencerminkan prediksi yang makin yakin, termasuk saat salah (*overconfident*), bukan penurunan ketepatan label. Pada test set, loss model ini 0,3205, lebih tinggi dari 0,2200 pada run awal 3 epoch, padahal Accuracy-nya hampir sama (0,9221 dibanding 0,9231).
- Apakah model sudah converge? Train Loss sudah konvergen (mendekati 0). Val Macro F1 mendatar di kisaran 0,74 sampai 0,77 sejak epoch 6, dengan fluktuasi sekitar 0,01 sampai 0,02 antar-epoch. Epoch 10 (0,7662) adalah puncak tunggal di antara epoch 9 (0,7456) dan 11 (0,7383), jadi lebih tepat dibaca sebagai fluktuasi di sekitar plateau daripada tren naik.
- Apakah perlu lebih banyak epoch? Tidak. Val Loss terbaik di epoch 4, Val Macro F1 sudah mendatar sejak epoch 6, dan early stopping terpicu di epoch 13.
- Apakah learning rate sesuai? Ya. Train Loss turun mulus ke sekitar 1% dari nilai epoch 1 tanpa kenaikan. Learning rate 2e-5 (Exp-1) dan 3e-5 (Exp-2) menghasilkan pola yang mirip, dengan selisih Val Macro F1 dalam rentang fluktuasi.
- Early stopping: terpicu di epoch 13 pada Exp-1 dan Exp-2, dan di epoch 10 pada Exp-3. Early stopping baru diizinkan berhenti setelah epoch ke-10 (`MIN_EPOCHS=10`), sehingga seluruh eksperimen tetap berjalan minimal 10 epoch.
 
#### 6.3.7 Model Summary
```
Total parameters    : 124,455,186
Trainable parameters: 124,455,186
 
Parameter per komponen:
  encoder.embeddings              :   38,796,288
  encoder.encoder (12 layer)      :   85,054,464
  encoder.pooler (tidak dipakai)  :      590,592
  heads (6 x Linear 768->3)       :       13,842
 
MultiHeadIndoBERT(
  (encoder): BertModel(
    (embeddings): BertEmbeddings(...)
    (encoder): BertEncoder((layer): ModuleList((0-11): 12 x BertLayer(...)))
    (pooler): BertPooler(...)
  )
  (dropout): Dropout(p=0.3, inplace=False)
  (heads): ModuleList(
    (0-5): 6 x Linear(in_features=768, out_features=3, bias=True)
  )
)
```
`BertPooler` terhitung dalam parameter, tetapi tidak dipakai pada `forward` (pooling memakai *mean pooling* sendiri), sehingga tidak menerima gradien.
 
**Model tersimpan:** `model_final/best_indobert_multihead.pt` (bobot Exp-1 epoch 10), tokenizer, dan `config.json` yang memuat konfigurasi, skor validasi, skor test, dan lingkungan.
 
---
 

## 7. EVALUATION **\[P\]**

### 7.1 Metrik Evaluasi

Metrik untuk klasifikasi teks multi-output: **Accuracy**, **Macro F1-Score** (metrik utama), **Weighted F1**, serta **F1 per kelas** (`Negatif`/`Netral`/`Positif`). Seluruh metrik dihitung per aspek lalu dirata-ratakan lintas 6 aspek (`kualitas`, `bahan`, `ukuran`, `desain`, `warna`, dan `kenyamanan`).

**Justifikasi pemilihan metrik:**

* **Accuracy:** Mengukur proporsi prediksi yang benar dari seluruh prediksi. Namun, *Accuracy* saja tidak cukup karena distribusi kelas pada dataset tidak seimbang dengan kelas `Netral` mendominasi sebagian besar aspek; model yang cenderung menebak kelas mayoritas tetap dapat memperoleh akurasi tinggi meskipun gagal mengenali kelas `Negatif`.

* **Macro F1-Score (Metrik Utama):** Menghitung rata-rata F1 dari setiap kelas dengan bobot yang sama sehingga performa pada kelas minoritas tetap diperhitungkan secara adil.

* **Weighted F1-Score:** Metrik pendukung yang memperhitungkan proporsi jumlah sampel pada setiap kelas.

* **F1-Score per Kelas:** Mengukur kemampuan model mengenali masing-masing sentimen secara terpisah. **F1 kelas `Negatif`** menjadi perhatian khusus karena menunjukkan kemampuan model dalam mendeteksi keluhan pelanggan sebagai informasi aspek produk yang perlu diperbaiki.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> **Catatan Skenario Pengujian:** Semua prediksi dievaluasi pada **test set** yang sama sebanyak **1.224 ulasan** (20% dari 6.120 ulasan bersih, `random_state=42`) yang tidak pernah dipakai saat training, tuning hyperparameter, maupun pemilihan checkpoint model. Model ML dilatih pada 4.896 data training, sedangkan IndoBERT menggunakan 4.406 data training dan 490 data validation untuk *early stopping* dan pemilihan checkpoint.

#### 7.2.1 Model 1 (Baseline)

Model baseline menggunakan **TF-IDF** sebagai metode ekstraksi fitur dan **Logistic Regression** (`class_weight='balanced'`) dengan pendekatan `MultiOutputClassifier`.

**Metrik (Test Set 20%, rata-rata 6 aspek):**

```
Baseline Tuned (Logistic Regression):
- Accuracy   : 0.8832
- Macro F1   : 0.7235
- Weighted F1: 0.8843
- F1 Negatif : 0.4498 | F1 Netral: 0.9227 | F1 Positif: 0.7980

```

**Confusion Matrix / Visualization:**

![Confusion Matrix Baseline Tuned Logistic Regression](img/confusion_matrix_baseline_tuned_lr.png)

*Memperlihatkan perbandingan antara label aktual dan prediksi Logistic Regression pada masing-masing aspek (cukup baik mengenali ulasan `Netral`, tetapi masih kesulitan mengidentifikasi ulasan `Negatif`).*

#### 7.2.2 Model 2 (Advanced/ML)

Model Advanced menggunakan **TF-IDF** dan **LightGBM** dengan pendekatan `ClassifierChain`, yang memungkinkan prediksi suatu aspek digunakan sebagai informasi tambahan untuk memprediksi aspek berikutnya.

**Metrik (Test Set 20%, Tuned):**

```
LightGBM ClassifierChain:
- Accuracy   : 0.9047
- Macro F1   : 0.7258
- Weighted F1: 0.9029
- F1 Negatif : 0.4143 | F1 Netral: 0.9388 | F1 Positif: 0.8244

```

**Confusion Matrix / Visualization:**

![Confusion Matrix LightGBM ClassifierChain](img/confusion_matrix_lightgbm_classifierchain.png)

**Feature Importance:**

![Feature Importance LightGBM](img/feature_importance.png)

*Mengidentifikasi fitur atau kata yang berkontribusi dalam proses prediksi pada masing-masing aspek (seperti kata terkait kualitas, bahan, ukuran, desain, warna, dan kenyamanan). Nilai feature importance menunjukkan kontribusi fitur dalam prediksi dan tidak selalu bermakna hubungan sebab-akibat.*

#### 7.2.3 Model 3 (Deep Learning)

Model Deep Learning menggunakan arsitektur **Multi-Head IndoBERT** dengan pretrained model `indobenchmark/indobert-base-p1` dan enam *output head* yang masing-masing memprediksi sentimen pada satu aspek secara simultan.

**Metrik (Test Set 20%, rata-rata 6 aspek):**

```
Multi-Head IndoBERT:
- Accuracy   : 0.9221
- Macro F1   : 0.7489
- Weighted F1: 0.9208
- F1 Negatif : 0.4405 | F1 Netral: 0.9529 | F1 Positif: 0.8534

```

**Confusion Matrix / Visualization:**

![Confusion Matrix Multi-Head IndoBERT](img/confusion_matrix_multi_head_indobert.png)

**Training History:**

* Grafik *training history* telah ditampilkan pada Section 6.3.6.

* Nilai terbaik *validation Macro F1* mencapai **0,7662 pada epoch ke-10**. Karena *training loss* terus turun sementara *validation loss* mulai meningkat setelah mencapai titik terbaiknya (indikasi *overfitting*), pelatihan dihentikan menggunakan *early stopping* pada **epoch ke-13**.

**Test Set Predictions:**

| Ulasan | Aspek | Aktual | Prediksi | Hasil | 
| ----- | ----- | ----- | ----- | ----- | 
| *"kurang tebal tekstur agak tipis dan agak lentur"* | Bahan | Negatif | Negatif | Benar | 
| *"ukuran beda label xxl tp ukuran xl"* | Ukuran | Negatif | Negatif | Benar | 
| *"pesen size m yang dikirim size s"* | Ukuran | Negatif | Negatif | Benar | 
| *"sebenernya bagus cuma bahan kainnya ga sesuai ekspektasi"* | Kualitas | Negatif | Netral | Salah | 
| *"pesen ukuran m tapi yang datang ukuran xl"* | Ukuran | Negatif | Positif | Salah | 
| *"bahan mulur seperti kaos olahraga"* | Bahan | Negatif | Netral | Salah | 
| *"hitam hitam kecil banget kaya ukuran m"* | Ukuran | Positif | Negatif | Salah | 

### 7.3 Perbandingan Ketiga Model

| Model | Accuracy | Macro F1 | Weighted F1 | F1 Negatif | Training Time | Inference Time / Ulasan | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Baseline Tuned (LR) | 0.8832 | 0.7235 | 0.8843 | **0.4498** | **16,6 s** | **0,148 ms** (CPU) | 
| Advanced (LightGBM Chain) | 0.9047 | 0.7258 | 0.9029 | 0.4143 | 62,2 s | 0,616 ms (CPU) | 
| Deep Learning (Multi-Head IndoBERT) | **0.9221** | **0.7489** | **0.9208** | 0.4405 | 414 s | 0,87 ms (GPU T4) / 70,9 ms (CPU) | 

> **Catatan Pengukuran:** *Training time* merupakan waktu pelatihan model pada eksperimen evaluasi (tidak menjumlahkan waktu tuning/eksperimen hyperparameter). Waktu *inference* IndoBERT pada CPU diukur menggunakan subset 200 ulasan, sedangkan pengukuran GPU T4 menggunakan keseluruhan *test set*.

**Visualisasi Perbandingan:**

* **Perbandingan Metrik Evaluasi:**
  ![Perbandingan Metrik Evaluasi](img/comparison_metrics.png)

* **Perbandingan Performa per Aspek:**
  ![Perbandingan Performa per Aspek](img/comparison_per_aspect.png)

* **Perbandingan Waktu Training & Inference:**
  ![Perbandingan Waktu Training dan Inference](img/comparison_time.png)

### 7.4 Analisis Hasil

1. **Model Terbaik:**
   **Multi-Head IndoBERT** merupakan model terbaik berdasarkan evaluasi pada *test set* dengan **Macro F1 sebesar 0,7489**, **Accuracy 0,9221**, dan **Weighted F1 0,9208**. Representasi bahasa kontekstual dan arsitektur enam *head* memungkinkannya menangkap pola sentimen lintas aspek secara bersamaan, meskipun deteksi kelas `Negatif` (`0,4405`) masih menjadi tantangan.

2. **Perbandingan dengan Baseline:**
   LightGBM meningkatkan Macro F1 sebesar **+0,0023** (menjadi `0,7258`) dan Accuracy menjadi `0,9047` dibanding Baseline Tuned LR (`0,7235`), namun F1 Negatifnya turun ke `0,4143`. Sebaliknya, Multi-Head IndoBERT memberikan lonjakan Macro F1 sebesar **+0,0254** dibanding LR, meskipun LR Tuned tetap mencatat skor F1 Negatif tertinggi di antara ketiganya (`0,4498`).

3. **Trade-off Performa, Kompleksitas, dan Waktu Training:**

   * **Logistic Regression:** Paling efisien (*training* 16,6 detik; *inference* CPU 0,148 ms), ideal untuk penerapan dengan keterbatasan sumber daya.

   * **LightGBM:** Membutuhkan waktu latih 62,2 detik dan *inference* 0,616 ms dengan kenaikan Macro F1 yang relatif tipis.

   * **IndoBERT:** Membutuhkan sumber daya terbesar (*training* 414 detik; ukuran model \~497,9 MB; *inference* CPU 70,9 ms), namun sepadan saat prioritas utama adalah performa klasifikasi maksimal dan sumber daya komputasi tersedia.

4. **Error Analysis:**

   * Kesalahan utama terpusat pada kelas `Negatif` di aspek `desain` dan `kenyamanan` akibat minimnya data latih negatif (masing-masing hanya sekitar 53 dan 63 sampel).

   * Model masih kesulitan memahami kalimat majemuk berkontras atau sindiran implisit, seperti *"sebenernya bagus cuma bahan kainnya ga sesuai ekspektasi"* (aktual `Negatif`, diprediksi `Netral`) dan *"pesen ukuran m tapi yang datang ukuran xl"* (aktual `Negatif`, diprediksi `Positif`).

   * Sebanyak **1.032 dari 6.120 ulasan bersih** tidak membahas aspek apa pun tetapi seluruhnya dilabeli `Netral`, yang memicu bias prediksi model ke arah kelas `Netral`.

5. **Overfitting/Underfitting dan Generalization Gap:**

   * **Logistic Regression:** Cukup stabil dengan selisih kecil antara CV Macro F1 (`0,7070`) dan Test Macro F1 (`0,7235`).

   * **LightGBM:** Mengalami penurunan tipis sebesar `0,0063` dari validasi (`0,7321`) ke test (`0,7258`).

   * **IndoBERT:** Menunjukkan celah generalisasi sebesar `0,0173` (Val Macro F1 `0,7662` ke Test `0,7489`) disertai kenaikan *validation loss* setelah epoch ke-10, menandakan indikasi *overfitting* ringan yang berhasil diredam dengan *early stopping*.

6. **Kesesuaian Inductive Bias:**

   * **Logistic Regression:** Asumsi hubungan linear dan independensi fitur TF-IDF efektif menangkap kata kunci eksplisit seperti *"tipis"*, *"tebal"*, *"kebesaran"*, dan *"kekecilan"* pada aspek `bahan` dan `ukuran`, tetapi gagal membaca negasi dan struktur klausa.

   * **LightGBM:** Mampu memodelkan pola non-linear dan keterkaitan antaraspek via `ClassifierChain`, namun tetap terbatas oleh representasi berbasis kata.

   * **IndoBERT:** *Inductive bias* berbasis *transformer* paling sesuai mempelajari representasi kata berdasarkan konteks, meski performanya tetap dibatasi oleh kualitas anotasi, jumlah sampel minoritas, dan konfigurasi pelatihan.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi \[P\] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik | 
| ----- | ----- | ----- | ----- | 
| F1 kelas `Negatif` rendah pada baseline | \[L\] Data / \[O\] Optimasi | Penerapan `class_weight='balanced'` dan tuning via `RandomizedSearchCV` | Macro F1 eksperimen awal naik `0,7155 → 0,7277`; F1 Negatif `0,4408 → 0,4618` *(hasil eksperimen sebelumnya)* | 
| Model linear memiliki keterbatasan dalam mempelajari pola non-linear dan hubungan antaraspek | \[M\] Model Design | Mengembangkan model LightGBM dengan pendekatan `ClassifierChain` | Macro F1 evaluasi terbaru mencapai `0,7258` | 
| Representasi TF-IDF memiliki keterbatasan dalam memahami konteks kalimat | \[M\] Model Design | Mengembangkan Multi-Head IndoBERT dengan enam *output head* | Macro F1 evaluasi terbaru mencapai `0,7489` | 
| Performa kelas `Negatif` pada aspek `desain` dan `kenyamanan` masih rendah | \[L\] Data / \[O\] Optimasi | Mengidentifikasi kebutuhan penambahan data negatif dan perbaikan distribusi kelas | Menjadi rekomendasi pengembangan selanjutnya karena sampel negatif pada kedua aspek masih terbatas | 
| *Validation loss* IndoBERT meningkat setelah mencapai nilai terbaik | \[O\] Optimasi | Menggunakan *early stopping* dan memilih *checkpoint* berdasarkan *validation Macro F1* | *Validation Macro F1* terbaik mencapai `0,7662` pada epoch ke-10 | 

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

* **Model Terbaik:**
  **Multi-Head IndoBERT** (`indobenchmark/indobert-base-p1`) merupakan model terbaik dalam proyek *Aspect-Based Sentiment Analysis* (ABSA) ini dengan capaian **Macro F1 sebesar 0,7489** pada *test set*.

* **Alasan:**

  1. **Performa Keseluruhan Tertinggi:** Multi-Head IndoBERT mengungguli Logistic Regression dan LightGBM pada tiga metrik utama sekaligus: **Accuracy (0,9221)**, **Macro F1 (0,7489)**, dan **Weighted F1 (0,9208)**.

  2. **Representasi Kontekstual & Arsitektur Multi-Head:** Penggunaan *pretrained* IndoBERT memungkinkan model memanfaatkan representasi bahasa Indonesia yang kontekstual, sementara arsitektur *multi-head* memungkinkan proses klasifikasi sentimen dilakukan secara bersamaan untuk enam aspek (`kualitas`, `bahan`, `ukuran`, `desain`, `warna`, dan `kenyamanan`).

  3. **Keterbatasan pada Kelas Negatif:** IndoBERT masih memiliki keterbatasan dalam mengenali kelas `Negatif` (`0,4405`), sehingga model terbaik berdasarkan performa keseluruhan belum tentu menjadi model terbaik untuk mendeteksi keluhan pelanggan.
* **Pencapaian Goals:**  
   1. **Otomatisasi Analisis Sentimen 6 Aspek untuk UMKM (SDG 8.2):** **Tercapai secara fungsional / prototipe**. Pipeline klasifikasi multi-aspek berhasil memprediksi sentimen pada enam aspek produk fesyen secara otomatis dengan akurasi keseluruhan `0,8843` (*Logistic Regression* tuned), `0,9067` (*LightGBM + ClassifierChain* tuned), hingga `0,9221` (*Multi-Head IndoBERT*), sehingga dapat membantu merangkum umpan balik pelanggan lebih cepat. Namun, karena skor `Macro F1` (`0,7277`–`0,7489`) dan `F1 Negatif` (`0,4183`–`0,4618`) masih moderat—serta belum terintegrasi langsung ke sistem operasional UMKM—pemanfaatannya di dunia nyata masih memerlukan validasi lanjutan terutama untuk mendeteksi keluhan spesifik.
   2. **Perbandingan Lintas Pendekatan (Linear, Gradient Boosting Berantai, dan Deep Learning Kontekstual):** **Tercapai**. Ketiga pendekatan telah diimplementasikan dan dievaluasi pada *test set* yang sama (`1.224` ulasan, `20%` *hold-out*): **Logistic Regression + TF-IDF** (`Accuracy 0,8843`, `Macro F1 0,7277`), **LightGBM + ClassifierChain + TF-IDF Unigram–Bigram** (`Accuracy 0,9067`, `Macro F1 0,7288`), dan **Multi-Head IndoBERT** (`Accuracy 0,9221`, `Macro F1 0,7489`), lengkap dengan analisis kelebihan, keterbatasan kelas minoritas, serta *trade-off* waktu komputasi dan inferensi.

### 8.2 Key Insights

**Insight dari Data:**
- Ketimpangan kelas ekstrem: kelas `Negatif` hanya 53–216 sampel per aspek dari 4.896 data latih.
- 1.032 dari 6.120 ulasan bersih tidak membahas aspek apa pun (semua aspek `netral`).
- Teks ulasan umumnya pendek (rata-rata 16,8 token; P95 39 token; max_len = 128 aman tanpa terpotong) dan kata negasi (tidak, kurang, bukan) penting dipertahankan agar sentimen tidak terbalik.

**Insight dari Modeling:**
- Tuning dan pembobotan kelas memberi kenaikan konsisten pada LR (Macro F1 uji 0,7155 → 0,7277) dan LightGBM (Mean Macro F1 CV 0,7110 → 0,7321, waktu CV turun dari 433,06s ke 133,38s).
- Pada IndoBERT (Exp-1, best di epoch 10 dengan Val Macro F1 0,7662), Val Loss naik ke 0,3447 akibat prediksi makin overconfident, tetapi Accuracy dan Macro F1 tetap stabil.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | [ Klasifikasi sentimen 3 kelas pada 6 aspek ulasan fashion dengan Macro F1 sebagai metrik utama dan test set 20% (1.224 sampel) terpisah sejak awal. ] | [ Accuracy tinggi bisa menipu saat data timpang; pantau Macro F1 dan F1 Negatif. ] |
| **M** – Model Design | [ Bandingkan 3 pendekatan: LR + TF-IDF, LightGBM + ClassifierChain + TF-IDF (1, 2), dan MultiHeadIndoBERT (mean pooling + 6 head). ] | [ Konteks Transformer (IndoBERT) lebih kuat dari bag-of-ngrams; dynamic padding mempercepat training. ] |
| **O** – Optimization | [ Tuning LR (RandomizedSearchCV), LightGBM (ParameterSampler + smoothed weights), dan IndoBERT (Exp-1..3, AdamW, fp16, early stopping min_epochs=10, patience=3). ] | [ Batasi daun pohon (num_leaves=15) agar tidak overfit; pilih checkpoint IndoBERT lewat Val Macro F1. ] |
| **P** – Predict & Evaluate | [ Uji semua model pada test set yang sama (1.224 ulasan) lewat metrik F1, contoh error, serta waktu training & inference. ] | [ Ada trade-off antara akurasi/konteks terbaik (IndoBERT) dan kecepatan ringan di CPU (LR & LightGBM). ] |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
[membantu penjual/tim produk memilah keluhan dan pujian per aspek secara otomatis agar perbaikan produk lebih cepat diprioritaskan.]

**Kontribusi terhadap SDGs:**  
[mendukung SDG 8 dan SDG 12 secara terbatas melalui pemetaan umpan balik kualitas produk, namun masih berupa prototipe offline dan belum teruji langsung menekan retur di lapangan.]

**Pembelajaran yang didapat:**  
[melatih perancangan pipeline ML/DL bebas kebocoran data, penanganan ketimpangan kelas,serta evaluasi trade-off performa vs kecepatan inferensi.]

---

## 9. FUTURE WORK (Opsional)

**Data:**
- [ ] Mengumpulkan lebih banyak data
- [ ] Menambah variasi data
- [ ] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
project/
├── data/                 # [L] dataset (jangan upload jika besar)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb      # [L]
│   ├── 02_data_preparation.ipynb          # [L]
│   ├── 03_model_design_baseline_ml.ipynb  # [M]
│   ├── 04_deep_learning_optimization.ipynb# [M+O]
│   └── 05_evaluation_comparison.ipynb     # [P]
├── src/                  # script modular
├── models/               # model tersimpan
├── reports/figures/
├── requirements.txt
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** 3.13 (Google Colab)

**Main Libraries (versi pada Colab):**
```
numpy==2.4.6 (>=1.26.0)
pandas==2.2.3
openpyxl==3.1.5
scikit-learn
lightgbm
torch
transformers
Sastrawi (opsional)
playwright==1.65.2 (terpasang di notebook baseline)
```

### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (`random_state=42`) pada split, KFold, dan model
- [ ] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Test set tidak dipakai saat training/tuning (tuning dan CV hanya pada data latih)
- [x] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML.
- Dataset harus tersedia dan cukup untuk melatih tiga model, termasuk deep learning.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ ... ] |
| Judul ide | [ ... ] |
| SDG & target yang dipilih | [ ... ] |
| Masalah nyata yang diangkat | [ ... ] |
| Tugas ML (Target & jenis tugas) | [ ... ] |
| Objective & metrik utama | [ ... ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ ... ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ] |
| Risiko & pertimbangan etika (bias, privasi) | [ ... ] |
| Referensi awal (minimal 2) | [ ... ] |
