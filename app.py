"""Demo Streamlit: Aspect-Based Sentiment Analysis ulasan fesyen Shopee.

Jalankan:  streamlit run app.py
Model IndoBERT otomatis diunduh dari Hugging Face (`anggiwahyu/IndoBert-PNM`)
atau dibaca dari folder lokal `model/` bila tersedia.
Opsional: `dataset_labeled_v6.xlsx` di samping file ini untuk mengaktifkan model Logistic Regression.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
DATA_FILE = BASE / "dataset_labeled_v6.xlsx"
HF_REPO_ID = "anggiwahyu/IndoBert-PNM"
WEIGHTS_FILENAME = "best_indobert_multihead.pt"
CONFIG_FILENAME = "config.json"

ASPECTS = ["aspek_kualitas", "aspek_bahan", "aspek_ukuran", "aspek_desain", "aspek_warna", "aspek_kenyamanan"]
ASPECT_NAMES = {a: a.replace("aspek_", "").capitalize() for a in ASPECTS}
LABELS = ["negatif", "netral", "positif"]
ICON = {"negatif": "🔴", "netral": "⚪", "positif": "🟢"}
MAX_LEN = 128
NOTE_NETRAL = "Label *netral* mencakup ulasan yang netral **dan** aspek yang tidak dibahas."


def preprocess_text(text: str) -> str:
    """Sama persis dengan pipeline training (Bab 5)."""
    text = str(text).lower()
    text = re.sub(
        r"\b(harga|styling|tampilan|saran tampilan|kualitas|warna|bahan|ukuran|kenyamanan)\s*:", " ", text
    )
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _resolve_model_file(filename: str) -> Path:
    """Ambil file dari folder lokal jika ada, jika tidak unduh dari Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    local_path = MODEL_DIR / filename
    if local_path.exists():
        return local_path
    return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=filename, repo_type="model"))


def _has_indobert_source() -> bool:
    """Cek apakah bobot lokal tersedia atau repo HF dapat diakses."""
    if (MODEL_DIR / WEIGHTS_FILENAME).exists():
        return True
    try:
        from huggingface_hub import HfApi

        return HfApi().file_exists(repo_id=HF_REPO_ID, filename=WEIGHTS_FILENAME, repo_type="model")
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------- IndoBERT
@st.cache_resource(show_spinner="Memuat IndoBERT dari Hugging Face (`anggiwahyu/IndoBert-PNM`)...")
def load_indobert():
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    config_path = _resolve_model_file(CONFIG_FILENAME)
    weights_path = _resolve_model_file(WEIGHTS_FILENAME)

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = cfg.get("model_name", "indobenchmark/indobert-base-p1")
    num_aspects = cfg.get("num_aspects", len(ASPECTS))
    num_classes = cfg.get("num_classes", len(LABELS))
    dropout_rate = cfg.get("dropout_rate", 0.3)

    class MultiHeadIndoBERT(nn.Module):
        def __init__(self, num_aspects=6, num_classes=3, dropout_rate=0.3):
            super().__init__()
            # Hanya konfigurasi yang diunduh; bobot diambil dari best_indobert_multihead.pt
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
            hidden = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(dropout_rate)
            self.heads = nn.ModuleList([nn.Linear(hidden, num_classes) for _ in range(num_aspects)])

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = self.dropout(pooled)
            return torch.stack([h(pooled) for h in self.heads], dim=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer_source = str(MODEL_DIR) if (MODEL_DIR / "tokenizer_config.json").exists() else HF_REPO_ID
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model = MultiHeadIndoBERT(num_aspects=num_aspects, num_classes=num_classes, dropout_rate=dropout_rate)
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()
    return model, tokenizer, device, cfg


def predict_indobert(texts, batch_size=32):
    import torch

    model, tokenizer, device, cfg = load_indobert()
    max_len = cfg.get("max_len", MAX_LEN)
    clean = [preprocess_text(t) for t in texts]
    probs = []
    with torch.no_grad():
        for i in range(0, len(clean), batch_size):
            enc = tokenizer(
                clean[i:i + batch_size],
                truncation=True,
                padding=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            probs.append(torch.softmax(model(enc["input_ids"], enc["attention_mask"]).float(), dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)  # (n, 6, 3)


# ---------------------------------------------------------------- Logistic Regression (opsional)
@st.cache_resource(show_spinner="Melatih Logistic Regression dari dataset (sekitar 15 detik)...")
def load_lr():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.pipeline import Pipeline

    df = pd.read_excel(DATA_FILE)
    df = df.dropna(subset=["ulasan"]).copy()
    df[ASPECTS] = df[ASPECTS].fillna("netral")
    df = df.drop_duplicates(subset=["ulasan"]).copy()
    df["clean"] = df["ulasan"].astype(str).apply(preprocess_text)
    df = df[df["clean"].str.split().str.len() > 2].reset_index(drop=True)
    y = df[ASPECTS].apply(lambda c: c.astype(str).str.strip().str.lower().map({"negatif": 0, "netral": 1, "positif": 2})).astype(int)
    comp = y.astype(str).agg("_".join, axis=1)
    strat = comp if comp.value_counts().min() >= 2 else None
    X_tr, _, y_tr, _ = train_test_split(df["clean"], y, test_size=0.2, random_state=42, stratify=strat)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", MultiOutputClassifier(LogisticRegression(class_weight="balanced", C=3, max_iter=1000, random_state=42))),
    ])
    return pipe.fit(X_tr, y_tr)


def predict_lr(texts):
    pipe = load_lr()
    clean = [preprocess_text(t) for t in texts]
    return np.stack([p for p in pipe.predict_proba(pd.Series(clean))], axis=1)  # (n, 6, 3)


# ---------------------------------------------------------------- UI
st.set_page_config(page_title="ABSA Ulasan Fesyen Shopee", page_icon="👕", layout="wide")
st.title("👕 Analisis Sentimen Berbasis Aspek – Ulasan Fesyen Shopee")
st.caption("Memprediksi sentimen (negatif / netral / positif) untuk 6 aspek: kualitas, bahan, ukuran, desain, warna, kenyamanan.")

available = {}
if _has_indobert_source():
    available["Multi-Head IndoBERT (utama)"] = predict_indobert
if DATA_FILE.exists():
    available["Logistic Regression (baseline)"] = predict_lr

with st.sidebar:
    st.header("Pengaturan")
    if not available:
        st.error(
            f"Tidak ada model. Pastikan repo Hugging Face `{HF_REPO_ID}` dapat diakses, "
            "folder `model/` tersedia, atau letakkan `dataset_labeled_v6.xlsx` di samping app.py."
        )
        st.stop()
    model_name = st.selectbox("Model", list(available))
    threshold = st.slider("Tandai 'kurang yakin' bila confidence di bawah", 0.40, 0.90, 0.60, 0.05)
    st.markdown("---")
    st.markdown(
        "**Catatan akurasi (test set, 1.224 ulasan)**\n\n"
        "- IndoBERT: Macro F1 0,749 · Acc 0,922\n"
        "- Logistic Regression: Macro F1 0,724 · Acc 0,883\n\n"
        "Kelas **negatif** adalah yang tersulit (F1 sekitar 0,44): sekitar 6 dari 10 keluhan bisa terlewat, "
        "terutama untuk *desain* dan *kenyamanan*. Gunakan sebagai alat bantu penyaring, bukan keputusan akhir."
    )
predict_fn = available[model_name]


def to_table(probs_row):
    rows = []
    for i, a in enumerate(ASPECTS):
        k = int(np.argmax(probs_row[i]))
        conf = float(probs_row[i][k])
        rows.append({
            "Aspek": ASPECT_NAMES[a],
            "Prediksi": f"{ICON[LABELS[k]]} {LABELS[k]}",
            "Confidence": conf,
            "Catatan": "kurang yakin" if conf < threshold else "",
            "P(negatif)": float(probs_row[i][0]),
            "P(netral)": float(probs_row[i][1]),
            "P(positif)": float(probs_row[i][2]),
        })
    return pd.DataFrame(rows)


tab1, tab2, tab3 = st.tabs(["Satu ulasan", "Banyak ulasan (CSV)", "Tentang model"])

with tab1:
    review = st.text_area(
        "Tulis ulasan pelanggan",
        height=130,
        key="rev_input",
        placeholder="Contoh: bahannya tipis dan ukurannya kekecilan, tapi warnanya bagus",
    )
    if st.button("Analisis", type="primary"):
        if len(review.split()) < 3:
            st.warning("Tulis minimal 3 kata, sama seperti syarat data latih.")
        else:
            with st.spinner("Memproses..."):
                probs = predict_fn([review])[0]
            df_out = to_table(probs)
            n_neg = int((df_out["Prediksi"].str.contains("negatif")).sum())
            if n_neg:
                st.error(
                    f"Terdeteksi keluhan pada {n_neg} aspek: "
                    + ", ".join(df_out.loc[df_out["Prediksi"].str.contains("negatif"), "Aspek"])
                )
            else:
                st.success("Tidak ada keluhan terdeteksi.")
            st.dataframe(
                df_out[["Aspek", "Prediksi", "Confidence", "Catatan"]],
                hide_index=True,
                use_container_width=True,
                column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f")},
            )
            st.caption(NOTE_NETRAL)
            st.bar_chart(
                df_out.set_index("Aspek")[["P(negatif)", "P(netral)", "P(positif)"]],
                color=["#d62728", "#9e9e9e", "#2ca02c"],
            )
            st.caption(f"Teks setelah pembersihan: `{preprocess_text(review)}`")

with tab2:
    st.markdown("Unggah CSV dengan kolom **ulasan** (maksimal 2.000 baris).")
    up = st.file_uploader("File CSV", type=["csv"])
    if up is not None:
        try:
            data = pd.read_csv(up)
        except Exception as e:  # noqa: BLE001
            st.error(f"CSV tidak bisa dibaca: {e}")
            data = None
        if data is not None:
            if "ulasan" not in data.columns:
                st.error(f"Kolom `ulasan` tidak ditemukan. Kolom yang ada: {list(data.columns)}")
            else:
                data = data.dropna(subset=["ulasan"]).head(2000).reset_index(drop=True)
                if st.button("Analisis semua", type="primary"):
                    with st.spinner(f"Memproses {len(data)} ulasan..."):
                        probs = predict_fn(data["ulasan"].astype(str).tolist())
                    out = data.copy()
                    for i, a in enumerate(ASPECTS):
                        out[a] = [LABELS[k] for k in probs[:, i, :].argmax(1)]
                        out[a + "_conf"] = probs[:, i, :].max(1).round(3)
                    st.session_state["batch_out"] = out
    if "batch_out" in st.session_state:
        out = st.session_state["batch_out"]
        st.subheader("Ringkasan sentimen per aspek")
        summ = pd.DataFrame({ASPECT_NAMES[a]: out[a].value_counts().reindex(LABELS, fill_value=0) for a in ASPECTS}).T
        st.bar_chart(summ, color=["#d62728", "#9e9e9e", "#2ca02c"])
        st.dataframe(summ.rename(columns=str.capitalize), use_container_width=True)
        st.subheader("Hasil")
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh hasil (CSV)",
            out.to_csv(index=False).encode("utf-8"),
            "hasil_absa.csv",
            "text/csv",
        )

with tab3:
    st.markdown(f"""
**Tugas:** klasifikasi multi-output, 6 aspek × 3 kelas, pada ulasan fesyen Shopee berbahasa Indonesia (SDG 8.2).
**Sumber model:** `{HF_REPO_ID}`

| Model | Accuracy | Macro F1 | F1 Negatif | Inference |
|---|:--:|:--:|:--:|:--:|
| Logistic Regression + TF-IDF | 0,883 | 0,724 | 0,450 | 0,15 ms (CPU) |
| LightGBM + ClassifierChain | 0,905 | 0,726 | 0,414 | 0,62 ms (CPU) |
| Multi-Head IndoBERT | 0,922 | 0,749 | 0,441 | 0,87 ms (GPU) / 71 ms (CPU) |

Selisih antar-model **tidak signifikan secara statistik** (bootstrap 95%). Target Macro F1 > 0,80 belum tercapai.

**Keterbatasan:** hanya 10–15 contoh negatif untuk *desain* dan *kenyamanan* di test set; label "tidak dibahas"
digabung dengan "netral"; keluhan halus atau campuran dengan pujian sering terlewat.
""")