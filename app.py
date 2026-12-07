"""
Aplikasi Streamlit - Prediksi Tagihan Rawat Inap (SPARCS New York 2023)
Final Project IS389 Data Analysis - Kelompok 2

Model : CatBoost (depth 6, iterations 500, learning_rate 0.1), 14 variabel
Target: log(1 + total_charges)  ->  dikembalikan ke dolar dengan expm1
Pipeline preprocessing (one-hot + target encoding) ikut tersimpan di model_catboost.joblib,
jadi aplikasi cukup mengirim 14 kolom mentah persis seperti di notebook.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Prediksi Tagihan Rawat Inap", page_icon="🏥", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model_catboost.joblib")


@st.cache_data
def load_meta():
    with open(HERE / "metadata.json", encoding="utf-8") as f:
        return json.load(f)


model, meta = load_model(), load_meta()
M = meta["metrics"]

# ---------------- Label bahasa Indonesia untuk dropdown ----------------
LBL = {
    "age_group": {"0 to 17": "0–17 tahun", "18 to 29": "18–29 tahun", "30 to 49": "30–49 tahun",
                  "50 to 69": "50–69 tahun", "70 or Older": "70 tahun ke atas"},
    "gender": {"F": "Perempuan", "M": "Laki-laki"},
    "type_of_admission": {"Emergency": "Darurat (Emergency)", "Urgent": "Mendesak (Urgent)",
                          "Elective": "Terencana (Elective)", "Newborn": "Bayi baru lahir (Newborn)",
                          "Trauma": "Trauma"},
    "emergency_department_indicator": {"Y": "Ya, masuk lewat UGD", "N": "Tidak lewat UGD"},
    "apr_severity_of_illness": {"Minor": "1 - Ringan", "Moderate": "2 - Sedang",
                                "Major": "3 - Berat", "Extreme": "4 - Sangat berat"},
    "apr_risk_of_mortality": {"Minor": "1 - Rendah", "Moderate": "2 - Sedang",
                              "Major": "3 - Tinggi", "Extreme": "4 - Sangat tinggi"},
    "apr_medical_surgical": {"Medical": "Medis (tanpa operasi)", "Surgical": "Bedah (operasi)"},
    "payment_typology_1": {"Medicare": "Medicare (asuransi pemerintah, umumnya lansia)",
                           "Medicaid": "Medicaid (asuransi pemerintah, berpenghasilan rendah)",
                           "Private Health Insurance": "Asuransi kesehatan swasta",
                           "Blue Cross/Blue Shield": "Blue Cross/Blue Shield (asuransi swasta)",
                           "Managed Care, Unspecified": "Managed care (tidak dirinci)",
                           "Self-Pay": "Bayar sendiri",
                           "Federal/State/Local/VA": "Pemerintah federal/negara bagian/lokal/veteran",
                           "Department of Corrections": "Lembaga pemasyarakatan",
                           "Miscellaneous/Other": "Lainnya"},
}
MDC_ID = {
    "PRE MDC": "Pre-MDC: transplantasi / ventilator jangka panjang",
    "DISEASES & DISORDERS OF THE NERVOUS SYSTEM": "Sistem saraf",
    "DISEASES & DISORDERS OF THE EYE": "Mata",
    "DISEASES & DISORDERS OF THE EAR, NOSE, MOUTH & THROAT": "Telinga, hidung, mulut & tenggorokan",
    "DISEASES & DISORDERS OF THE RESPIRATORY SYSTEM": "Sistem pernapasan",
    "DISEASES & DISORDERS OF THE CIRCULATORY SYSTEM": "Jantung & pembuluh darah",
    "DISEASES & DISORDERS OF THE DIGESTIVE SYSTEM": "Sistem pencernaan",
    "DISEASES & DISORDERS OF THE HEPATOBILIARY SYSTEM & PANCREAS": "Hati, empedu & pankreas",
    "DISEASES & DISORDERS OF THE MUSCULOSKELETAL SYSTEM & CONN TISSUE": "Otot, tulang & jaringan ikat",
    "DISEASES & DISORDERS OF THE SKIN, SUBCUTANEOUS TISSUE & BREAST": "Kulit, jaringan bawah kulit & payudara",
    "ENDOCRINE, NUTRITIONAL & METABOLIC DISEASES & DISORDERS": "Endokrin, gizi & metabolik",
    "DISEASES & DISORDERS OF THE KIDNEY & URINARY TRACT": "Ginjal & saluran kemih",
    "DISEASES & DISORDERS OF THE MALE REPRODUCTIVE SYSTEM": "Reproduksi pria",
    "DISEASES & DISORDERS OF THE FEMALE REPRODUCTIVE SYSTEM": "Reproduksi wanita",
    "PREGNANCY, CHILDBIRTH & THE PUERPERIUM": "Kehamilan, persalinan & nifas",
    "NEWBORNS & OTHER NEONATES WITH CONDTN ORIG IN PERINATAL PERIOD": "Bayi baru lahir (perinatal)",
    "DISEASES & DISORDERS OF BLOOD, BLOOD FORMING ORGANS, IMMUNOLOG DISORD": "Darah & imunologi",
    "MYELOPROLIFERATIVE DISEASES & DISORDERS, POORLY DIFFERENTIATED NEOPLASM": "Kanker darah / neoplasma",
    "INFECTIOUS & PARASITIC DISEASES, SYSTEMIC OR UNSPECIFIED SITES": "Infeksi & parasit (sistemik)",
    "MENTAL DISEASES & DISORDERS": "Gangguan jiwa",
    "ALCOHOL/DRUG USE & ALCOHOL/DRUG INDUCED ORGANIC MENTAL DISORDERS": "Penyalahgunaan alkohol/obat",
    "INJURIES, POISONINGS & TOXIC EFFECTS OF DRUGS": "Cedera & keracunan",
    "BURNS": "Luka bakar",
    "FACTORS INFLUENCING HLTH STAT & OTHR CONTACTS WITH HLTH SERVCS": "Faktor lain yang memengaruhi kesehatan",
    "MULTIPLE SIGNIFICANT TRAUMA": "Trauma berat ganda",
    "HUMAN IMMUNODEFICIENCY VIRUS INFECTIONS": "Infeksi HIV",
}
AREA_ID = {"New York City": "Kota New York", "Long Island": "Long Island", "Hudson Valley": "Hudson Valley",
           "Capital/Adirond": "Capital / Adirondack", "Central NY": "New York Tengah",
           "Finger Lakes": "Finger Lakes", "Western NY": "New York Barat"}
ORDER = {"age_group": ["0 to 17", "18 to 29", "30 to 49", "50 to 69", "70 or Older"],
         "apr_severity_of_illness": ["Minor", "Moderate", "Major", "Extreme"],
         "apr_risk_of_mortality": ["Minor", "Moderate", "Major", "Extreme"]}


def pilih(label, col, help=None, default=None):
    """Dropdown: menampilkan label Indonesia, mengirim nilai asli dataset ke model."""
    opts = ORDER.get(col, meta["cats"][col])
    idx = opts.index(default) if default in opts else 0
    return st.selectbox(label, opts, index=idx, format_func=lambda v: LBL[col].get(v, v), help=help, key=col)


def usd(x):
    return f"${x:,.0f}".replace(",", ".")


def dec(x, n=3):
    """angka desimal gaya Indonesia: 0.925 -> 0,925"""
    return f"{x:.{n}f}".replace(".", ",")


def ribu(x):
    return f"{x:,}".replace(",", ".")


# ---------------- Tampilan ----------------
st.title("🏥 Prediksi Tagihan Rawat Inap")
st.caption("Estimasi *total charges* (tagihan rumah sakit, USD) pasien rawat inap di New York, "
           "dilatih dari data SPARCS 2023. Final Project IS389 - Kelompok 2.")

with st.expander("ℹ️ Tentang model"):
    st.markdown(
        f"""
- **Algoritma:** CatBoost Regressor (depth 6, iterations 500, learning rate 0,1), terpilih dari 7 model lewat grid search 5-fold.
- **Data:** SPARCS New York 2023, sampel 100.000 pasien → {ribu(M['n_train'] + M['n_test'])} baris bersih
  ({ribu(M['n_train'])} latih / {ribu(M['n_test'])} uji).
- **Kinerja di data uji:** R² (log) **{dec(M['r2_log'])}**, R² (dolar) **{dec(M['r2_usd'])}**,
  MAE **{usd(M['mae_usd'])}**, RMSE **{usd(M['rmse_usd'])}**, MAPE **{dec(M['mape_pct'], 1)}%**.
- **Jurnal acuan:** Rao et al. (2024), CatBoost R² 0,8525.
- Hasil hanya estimasi untuk keperluan akademik, **bukan** tagihan resmi rumah sakit.
""")

c1, c2 = st.columns(2, gap="large")

with c1:
    st.subheader("👤 Data pasien")
    age = pilih("Kelompok umur", "age_group", default="50 to 69")
    gender = pilih("Jenis kelamin", "gender")
    payer = pilih("Pembayar utama", "payment_typology_1", default="Medicare")

    st.subheader("🚑 Perawatan")
    los = st.number_input("Lama rawat inap (hari)", min_value=1, max_value=120, value=4, step=1,
                          help="Variabel paling berpengaruh di model. 120 berarti 120 hari atau lebih.")
    adm = pilih("Tipe penerimaan", "type_of_admission")
    ed = pilih("Masuk lewat UGD?", "emergency_department_indicator")

    st.subheader("🏨 Rumah sakit")
    areas = meta["cats"]["hospital_service_area"]
    area = st.selectbox("Wilayah rumah sakit", areas, format_func=lambda v: AREA_ID.get(v, v))
    fac_in_area = sorted([f for f, a in meta["facility_area"].items() if a == area],
                         key=lambda f: meta["facility_name"][f])
    fac = st.selectbox(f"Nama rumah sakit ({len(fac_in_area)} RS di wilayah ini)", fac_in_area,
                       format_func=lambda f: meta["facility_name"][f])

with c2:
    st.subheader("🩺 Diagnosis")
    mdcs = sorted(meta["cats"]["diagnosis_group"], key=lambda m: MDC_ID.get(m, m))
    mdc = st.selectbox("Kelompok diagnosis (sistem organ / MDC)", mdcs,
                       index=mdcs.index("DISEASES & DISORDERS OF THE CIRCULATORY SYSTEM"),
                       format_func=lambda m: MDC_ID.get(m, m.title()))

    drgs = sorted([d for d, m in meta["drg_mdc"].items() if m == mdc], key=lambda d: -meta["drg_n"][d])
    drg = st.selectbox(f"Kelompok kasus APR-DRG ({len(drgs)} pilihan, urut dari paling sering)", drgs,
                       format_func=lambda d: f"{d} - {meta['drg_desc'][d].capitalize()}",
                       help="Kode DRG menentukan kelompok kasus untuk penagihan.")
    ms = meta["drg_ms"][drg]
    st.caption(f"Jenis perawatan otomatis mengikuti DRG: **{LBL['apr_medical_surgical'][ms]}**")

    ccsrs = [c for c in meta["mdc_ccsr"][mdc] if c in meta["ccsr_desc"]]
    ccsr = st.selectbox(f"Diagnosis utama CCSR ({len(ccsrs)} pilihan, urut dari paling sering)", ccsrs,
                        format_func=lambda c: f"{c} - {meta['ccsr_desc'][c]}")

    sev = pilih("Tingkat keparahan penyakit", "apr_severity_of_illness", default="Moderate")
    mort = pilih("Risiko kematian", "apr_risk_of_mortality", default="Minor")

st.divider()
if st.button("💰 Hitung estimasi tagihan", type="primary", width="stretch"):
    X = pd.DataFrame([{
        "length_of_stay": los, "age_group": age, "gender": gender, "type_of_admission": adm,
        "emergency_department_indicator": ed, "diagnosis_group": mdc, "apr_severity_of_illness": sev,
        "apr_risk_of_mortality": mort, "apr_medical_surgical": ms, "payment_typology_1": payer,
        "hospital_service_area": area, "permanent_facility_id": fac, "apr_drg_code": drg,
        "ccsr_diagnosis_code": ccsr,
    }])
    p_log = float(model.predict(X)[0])
    pred = float(np.expm1(p_log))
    lo, hi = np.expm1(p_log + M["resid_q10"]), np.expm1(p_log + M["resid_q90"])

    k1, k2, k3 = st.columns(3)
    k1.metric("Estimasi tagihan", usd(pred))
    k2.metric("Kisaran wajar (80% pasien serupa)", f"{usd(lo)} – {usd(hi)}")
    k3.metric("Rata-rata per hari", usd(pred / los))
    st.caption("Kisaran dihitung dari sebaran kesalahan model di data uji (persentil 10–90). "
               f"Rata-rata kesalahan model (MAPE) sekitar {M['mape_pct']:.0f}%.")
    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(X.T.astype(str).rename(columns={0: "nilai"}), width="stretch")
else:
    st.info("Isi data di atas, lalu tekan **Hitung estimasi tagihan**.")
