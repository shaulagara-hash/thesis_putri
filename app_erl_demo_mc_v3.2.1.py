import os
import base64
import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import gamma, gammaincc
import altair as alt

st.set_page_config(page_title="Demo ERL Trafo - Sidang Thesis", layout="wide")

# =========================================================
# DATA PARAMETER WEIBULL PER BRAND
# =========================================================
BRAND_PARAMS = {
    "abb": {"beta": 1.5212599270545302, "eta": 83.56132557568685},
    "asltom": {"beta": 2.1355496444363853, "eta": 44.2124439338663},
    "cg pauwell": {"beta": 1.5419980413111927, "eta": 72.08482981203952},
    "hyundai": {"beta": 3.347688809625375, "eta": 39.322160165128075},
    "meiden": {"beta": 8.972601250980013, "eta": 34.641888857122325},
    "pasti": {"beta": 1.6201995533362807, "eta": 86.86779756112215},
    "unindo": {"beta": 2.437394190302867, "eta": 26.75058367841833},
    "xd sakti": {"beta": 3.2755702306244663, "eta": 46.1752808128336},
    "telk": {"beta": 8.972601250980013, "eta": 34.641888857122325},
    "shandong taikai": {"beta": 3.2755702306244663, "eta": 46.1752808128336},
    "elsewedy electric": {"beta": 3.2755702306244663, "eta": 46.1752808128336},
    "elin": {"beta": 3.347688809625375, "eta": 39.322160165128075},
    "siemens": {"beta": 1.5212599270545302, "eta": 83.56132557568685},
    "tbea koncar": {"beta": 3.347688809625375, "eta": 39.322160165128075},
    "schneider": {"beta": 3.2755702306244663, "eta": 46.1752808128336},
    "ganz": {"beta": 2.1355496444363853, "eta": 44.2124439338663},
    "sintra": {"beta": 1.5419980413111927, "eta": 72.08482981203952},
    "b&d": {"beta": 3.2755702306244663, "eta": 46.1752808128336},
    "hitachi": {"beta": 2.437394190302867, "eta": 26.75058367841833},
    "union": {"beta": 2.437394190302867, "eta": 26.75058367841833},
    "westinghouse": {"beta": 2.1355496444363853, "eta": 44.2124439338663},
    "ge": {"beta": 1.5212599270545302, "eta": 83.56132557568685},
}

SCORE_MAP = {"Good": 1.0, "Fair": 0.6, "Poor": 0.2}
CLASS_COLOR = {"Good": "#2ca02c", "Fair": "#e6a700", "Poor": "#d62728"}

DF_TOP_WEIGHTS = {
    "Current & Load": 0.60,
    "Through Fault": 0.20,
    "Power Factor": 0.10,
    "Voltage": 0.05,
    "Frequency": 0.05,
}

CF_TOP_WEIGHTS = {
    "DGA": 0.30,
    "Furan": 0.30,
    "Oil Characteristic": 0.15,
    "Tan Delta": 0.15,
    "IR / PI": 0.10,
}

MC_DEFAULTS = {
    "n_draws": 1024,
    "seed": 42,
    "se_logeta": 0.10,
    "se_beta": 0.20,
    "rho": -0.30,
    "width95_df": 0.16,
    "width95_cf": 0.20,
}

# =========================================================
# RANK / SCORE HELPERS (mengikuti notebook)
# =========================================================
RANK = {"Good": 0, "Fair": 1, "Poor": 2}
UNRANK = {v: k for k, v in RANK.items()}


def worst_of(classes):
    ranks = [RANK[c] for c in classes if c in RANK]
    if not ranks:
        return np.nan
    return UNRANK[max(ranks)]


def score_of(label):
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return np.nan
    return SCORE_MAP.get(label, np.nan)


def wavg(scores, weights):
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = ~np.isnan(scores)
    if not np.any(mask):
        return np.nan
    return float(np.sum(scores[mask] * weights[mask]) / np.sum(weights[mask]))


# =========================================================
# RAW -> CLASS (DEGRADATION FACTOR)  -- identik dengan notebook
# =========================================================
def class_v_pu_avg(v):
    if v < 0.97 or v > 1.05:
        return "Poor"
    if v < 0.99 or v > 1.04:
        return "Fair"
    return "Good"


def class_v_pu_imbalance(x):  # fraction, 0.012 = 1.2%
    if x <= 0.010:
        return "Good"
    if x <= 0.025:
        return "Fair"
    return "Poor"


def class_clf_mean(x):
    if x <= 0.50:
        return "Good"
    if x <= 0.90:
        return "Fair"
    return "Poor"


def class_thermal_stress(x):
    if x <= 0.25:
        return "Good"
    if x <= 0.81:
        return "Fair"
    return "Poor"


def class_current_imbalance(x):  # fraction
    if x <= 0.025:
        return "Good"
    if x <= 0.10:
        return "Fair"
    return "Poor"


def pf_magnitude_class(pf):
    if pf >= 0.98:
        return "Good"
    if pf >= 0.95:
        return "Fair"
    return "Poor"


def apply_pf_flow_modifier(base_class, power_flow_type):
    rank = RANK[base_class]
    pft = str(power_flow_type).strip().lower()
    if pft == "reverse-lagging":
        if base_class != "Good":
            rank += 1
    elif pft == "reverse-leading":
        rank += 1
    rank = max(0, min(2, rank))
    return UNRANK[rank]


def class_freq_dev_mean(x):  # Hz
    if x <= 0.05:
        return "Good"
    if x <= 0.10:
        return "Fair"
    return "Poor"


def class_freq_max(x):  # Hz
    if x <= 50.30:
        return "Good"
    if x <= 50.50:
        return "Fair"
    return "Poor"


def class_freq_min(x):  # Hz
    if x >= 49.70:
        return "Good"
    if x >= 49.50:
        return "Fair"
    return "Poor"


def class_load_factor_mean(x):
    if x <= 0.50:
        return "Good"
    if x <= 0.90:
        return "Fair"
    return "Poor"


def class_load_factor_max(x):
    if x <= 0.90:
        return "Good"
    if x <= 1.05:
        return "Fair"
    return "Poor"


def class_load_overall(mean_c, max_c, load_max_val):
    if mean_c == "Good" and load_max_val > 1.10:
        return "Poor"
    return worst_of([mean_c, max_c])


def class_perct_tfc(p):  # %
    if p < 1:
        return "Good"
    if p <= 10:
        return "Fair"
    return "Poor"


def class_tfc_freq(n):  # events/month
    if n == 0:
        return "Good"
    if n <= 2:
        return "Fair"
    return "Poor"


def class_tfc_raw(t):  # kA^2*s
    if t < 5:
        return "Good"
    if t <= 20:
        return "Fair"
    return "Poor"


# =========================================================
# PILAR DF DARI RAW (internal weights = notebook)
# =========================================================
def df_pillar_current_load(thermal, clf, cur_imb, load_overall):
    scores = [score_of(clf), score_of(thermal), score_of(cur_imb), score_of(load_overall)]
    weights = [0.2, 0.4, 0.2, 0.2]
    return wavg(scores, weights)


def df_pillar_voltage(v_avg_c, v_imb_c):
    scores = [score_of(v_avg_c), score_of(v_imb_c)]
    weights = [0.3, 0.7]
    return wavg(scores, weights)


# =========================================================
# RAW -> CLASS / SCORE (CONDITION FACTOR)  -- mengikuti notebook
# =========================================================
def score_dga_level(label):
    return {"≤ T1": 1.0, "T1 - T2": 0.6, "> T2": 0.2}.get(label, np.nan)


def score_dga_delta(label):
    return {"OK (≤ T3)": 1.0, "OK": 1.0, "> T3 (naik signifikan)": 0.5, "> T3": 0.5}.get(label, np.nan)


def score_dga_rate(label):
    return {"OK (≤ T4)": 1.0, "OK": 1.0, "> T4 (laju tinggi)": 0.5, "> T4": 0.5}.get(label, np.nan)


def score_dga_composite(label):
    return {"Status 1": 1.0, "Status 2": 0.6, "Status 3": 0.2}.get(label, np.nan)


def pillar_dga(level, delta, rate, comp):
    parts = [score_dga_level(level), score_dga_delta(delta), score_dga_rate(rate), score_dga_composite(comp)]
    return wavg(parts, [0.25, 0.25, 0.25, 0.25])


FURAN_MAP = {
    "Normal": 1.0,
    "Accelerated": 0.8,
    "Hazard Zone": 0.4,
    "High Risk": 0.1,
    "End of Expected Life": 0.0,
}


def pillar_furan(label):
    return FURAN_MAP.get(label, np.nan)


def map_gfp(label):
    return {"Good": 1.0, "Fair": 0.6, "Poor": 0.2}.get(label, np.nan)


def pillar_oil(bdv, moisture, acid, ift, color):
    parts = [map_gfp(bdv), map_gfp(moisture), map_gfp(acid), map_gfp(ift), map_gfp(color)]
    return wavg(parts, [0.30, 0.30, 0.20, 0.15, 0.05])


TANDELTA_MAP = {
    "Good condition": 1.0,
    "Fair (stable/moderate, normal)": 0.8,
    "Fair (elevated / rapid slope)": 0.6,
    "Fair (abnormal + elevated/rapid)": 0.5,
    "Poor condition": 0.0,
}


def pillar_tandelta(label):
    return TANDELTA_MAP.get(label, np.nan)


def score_ir(label):
    return {"Good": 1.0, "Fair": 0.8, "Poor": 0.4, "Critical": 0.1}.get(label, np.nan)


def score_pi(label):
    return {"Good": 1.0, "Fair": 0.8, "Questionable": 0.7, "Poor": 0.4, "Dangerous": 0.0}.get(label, np.nan)


def pillar_ir(ir, pi):
    return wavg([score_ir(ir), score_pi(pi)], [0.30, 0.70])


# =========================================================
# RAW NUMERIK -> KELAS (CONDITION FACTOR) -- threshold dari notebook Step 7 & 8
# =========================================================
# --- DGA: konsentrasi gas (ppm) vs ambang IEEE T1/T2 (sisi O2/N2 > 0.2 sbg default kebijakan) ---
# Format: gas -> (T1, T2). Level: <=T1 Good, <=T2 Fair, >T2 Poor
DGA_T1_T2 = {
    "H2 (Hidrogen)":        (40, 90),
    "CH4 (Metana)":         (20, 50),
    "C2H6 (Etana)":         (15, 40),
    "C2H4 (Etilena)":       (50, 100),
    "C2H2 (Asetilena)":     (2, 7),
    "CO (Karbon Monoksida)": (500, 600),
    "CO2 (Karbon Dioksida)": (5000, 7000),
}


def class_dga_gas(value, t1, t2):
    if value <= t1:
        return "≤ T1"
    if value <= t2:
        return "T1 - T2"
    return "> T2"


# Worst-of khusus untuk kode level DGA (≤ T1 < T1 - T2 < > T2)
_DGA_RANK = {"≤ T1": 0, "T1 - T2": 1, "> T2": 2}
_DGA_UNRANK = {v: k for k, v in _DGA_RANK.items()}


def worst_of_dga(codes):
    ranks = [_DGA_RANK[c] for c in codes if c in _DGA_RANK]
    if not ranks:
        return "≤ T1"  # default aman bila tidak ada data valid
    return _DGA_UNRANK[max(ranks)]


def dga_level_to_class(code):
    return {"≤ T1": "Good", "T1 - T2": "Fair", "> T2": "Poor"}.get(code, "Good")


def class_bdv(x):  # kV, tinggi = baik
    return "Good" if x > 50 else ("Fair" if x >= 40 else "Poor")


def class_moisture(x):  # ppm, rendah = baik
    return "Good" if x < 20 else ("Fair" if x <= 30 else "Poor")


def class_acid(x):  # mg KOH/g, rendah = baik
    return "Good" if x < 0.10 else ("Fair" if x <= 0.20 else "Poor")


def class_ift(x):  # mN/m, tinggi = baik (inhibited)
    return "Good" if x > 28 else ("Fair" if x >= 22 else "Poor")


def class_color(x):  # ISO, rendah = baik (kebijakan PLN)
    return "Good" if x <= 3.5 else "Poor"


def class_2fal(ppb):  # furan, rendah = baik
    if ppb < 473:
        return "Normal"
    if ppb < 2197:
        return "Accelerated"
    if ppb < 3564:
        return "Hazard Zone"
    if ppb < 4919:
        return "High Risk"
    return "End of Expected Life"


def class_tandelta_raw(x):  # ratio, rendah = baik
    if x < 0.5:
        return "Good"
    if x <= 1.0:
        return "Fair"
    return "Poor"


def tandelta_label_from_class(cls):
    # peta kelas dasar ABS ke label skor yang dipakai pillar_tandelta
    return {"Good": "Good condition", "Fair": "Fair (stable/moderate, normal)", "Poor": "Poor condition"}.get(cls)


def class_ir_raw(x):  # MΩ, tinggi = baik
    if x <= 100:
        return "Critical"
    if x <= 500:
        return "Poor"
    if x <= 1000:
        return "Fair"
    return "Good"


def class_pi_raw(x):  # ratio, tinggi = baik
    if x < 1.0:
        return "Dangerous"
    if x <= 1.1:
        return "Poor"
    if x <= 1.25:
        return "Questionable"
    if x <= 2.0:
        return "Fair"
    return "Good"


# =========================================================
# FUNGSI WEIBULL & MONTE CARLO
# =========================================================
def weibull_mrl(age: float, beta: float, eta: float) -> float:
    if any(pd.isna([age, beta, eta])) or age < 0 or beta <= 0 or eta <= 0:
        return np.nan
    x = (age / eta) ** beta
    if x > 700:
        hazard = (beta / eta) * (age / eta) ** (beta - 1.0)
        return 1.0 / hazard if hazard > 0 else np.nan
    return (eta / beta) * np.exp(x) * gamma(1.0 / beta) * gammaincc(1.0 / beta, x)


def weibull_mrl_vec(age, beta, eta):
    age = np.asarray(age, dtype="float64")
    beta = np.asarray(beta, dtype="float64")
    eta = np.asarray(eta, dtype="float64")
    out = np.full_like(age, np.nan, dtype="float64")
    ok = np.isfinite(age) & np.isfinite(beta) & np.isfinite(eta) & (age >= 0) & (beta > 0) & (eta > 0)
    if not np.any(ok):
        return out
    idx = np.flatnonzero(ok)
    a = age[ok]; b = beta[ok]; e = eta[ok]
    x = (a / e) ** b
    big = x > 700
    if np.any(big):
        hazard = (b[big] / e[big]) * (a[big] / e[big]) ** (b[big] - 1.0)
        out[idx[big]] = np.where(hazard > 0, 1.0 / hazard, np.nan)
    small = ~big
    if np.any(small):
        xs = x[small]; bs = b[small]; es = e[small]
        out[idx[small]] = (es / bs) * np.exp(xs) * gamma(1.0 / bs) * gammaincc(1.0 / bs, xs)
    return out


def weibull_reliability_curve(beta: float, eta: float, max_age: float):
    ages = np.linspace(0, max_age, 250)
    rel = np.exp(-((ages / eta) ** beta))
    return pd.DataFrame({"Umur (tahun)": ages, "Reliability": rel}).set_index("Umur (tahun)")


def beta_params_from_mean_strength(m, S, eps=1e-6):
    m = float(np.clip(m, eps, 1 - eps))
    S = max(float(S), 2.0)
    return m * S, (1 - m) * S


def strength_from_95band(m, width95, eps=1e-6, smin=2.0):
    m = float(np.clip(m, eps, 1 - eps))
    sd = width95 / 3.92
    S = m * (1 - m) / (sd**2) - 1.0
    return float(max(S, smin))


def draw_beta_around_from95(mean_value, width95, size, rng):
    S = strength_from_95band(mean_value, width95)
    a, b = beta_params_from_mean_strength(mean_value, S)
    return rng.beta(a, b, size=size)


def draw_joint_logeta_beta(mu_logeta, se_logeta, mu_beta, se_beta, rho, size, rng):
    cov = np.array([
        [se_logeta**2, rho * se_logeta * se_beta],
        [rho * se_logeta * se_beta, se_beta**2],
    ])
    means = np.array([mu_logeta, mu_beta])
    z = rng.multivariate_normal(means, cov, size=size)
    logeta = z[:, 0]
    beta = np.clip(z[:, 1], 0.2, 10.0)
    eta = np.exp(logeta)
    return eta, beta


def run_monte_carlo(age_years, beta, eta, DF, CF, cfg):
    if any(pd.isna([age_years, beta, eta, DF, CF])):
        return None
    if age_years < 0 or beta <= 0 or eta <= 0 or DF <= 0 or CF <= 0:
        return None

    rng = np.random.default_rng(int(cfg["seed"]))
    mu_logeta = np.log(max(float(eta), 1e-9))
    eta_draws, beta_draws = draw_joint_logeta_beta(
        mu_logeta, cfg["se_logeta"], float(beta), cfg["se_beta"], cfg["rho"], int(cfg["n_draws"]), rng
    )
    df_draws = draw_beta_around_from95(float(np.clip(DF, 1e-6, 1.0)), cfg["width95_df"], int(cfg["n_draws"]), rng)
    cf_draws = draw_beta_around_from95(float(np.clip(CF, 1e-6, 1.0)), cfg["width95_cf"], int(cfg["n_draws"]), rng)
    f_draws = np.clip(df_draws * cf_draws, 1e-9, 1.0)
    eta_eff_draws = eta_draws * f_draws
    age_vec = np.full(int(cfg["n_draws"]), float(age_years), dtype="float64")
    erl_draws = weibull_mrl_vec(age_vec, beta_draws, eta_eff_draws)

    valid = np.isfinite(erl_draws)
    if valid.sum() == 0:
        return None

    draw_df = pd.DataFrame({
        "beta_draw": beta_draws[valid],
        "eta_draw": eta_draws[valid],
        "DF_draw": df_draws[valid],
        "CF_draw": cf_draws[valid],
        "F_draw": f_draws[valid],
        "eta_eff_draw": eta_eff_draws[valid],
        "ERL_draw": erl_draws[valid],
    })

    return {
        "draw_df": draw_df,
        "p10": float(draw_df["ERL_draw"].quantile(0.10)),
        "p50": float(draw_df["ERL_draw"].quantile(0.50)),
        "p90": float(draw_df["ERL_draw"].quantile(0.90)),
        "mean": float(draw_df["ERL_draw"].mean()),
        "std": float(draw_df["ERL_draw"].std(ddof=0)),
    }


def mc_input_explanation_df():
    return pd.DataFrame([
        ["Jumlah iterasi (1024)", "Banyaknya simulasi yang dijalankan. Semakin besar, hasil distribusi semakin stabil.", "1024"],
        ["Random seed (42)", "Angka pengunci agar hasil simulasi tetap sama saat dijalankan ulang.", "42"],
        ["SE log eta (0.10)", "Besarnya ketidakpastian pada parameter eta. Semakin besar, sebaran umur statistik semakin lebar.", "0.10"],
        ["SE beta (0.20)", "Besarnya ketidakpastian pada bentuk kurva Weibull. Semakin besar, variasi pola aging semakin lebar.", "0.20"],
        ["Korelasi rho (-0.30)", "Hubungan antara perubahan beta dan eta saat disampling bersama. Nilai negatif berarti saat satu naik, yang lain cenderung sedikit turun.", "-0.30"],
        ["Lebar DF 95% (0.16)", "Rentang ketidakpastian untuk Degradation Factor di sekitar nilai tengahnya.", "0.16"],
        ["Lebar CF 95% (0.20)", "Rentang ketidakpastian untuk Condition Factor di sekitar nilai tengahnya.", "0.20"],
    ], columns=["Parameter", "Penjelasan sederhana", "Default notebook"])


def class_badge(label):
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return "—"
    color = CLASS_COLOR.get(label, "#888")
    return f"<span style='background:{color};color:#fff;padding:2px 10px;border-radius:10px;font-weight:700;font-size:0.85rem;'>{label}</span>"


# =========================================================
# HEADER + BACKGROUND TRAFO
# =========================================================
def _img_b64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return None


base_dir = os.path.dirname(os.path.abspath(__file__))
_bg_path = os.path.join(base_dir, "background_trafo.png")
if not os.path.exists(_bg_path):
    _bg_path = os.path.join(base_dir, "background_trafo.jpg")
_bg_b64 = _img_b64(_bg_path)

if _bg_b64:
    st.markdown(
        f"""
        <div style="
            position: relative;
            width: 100%;
            border-radius: 14px;
            overflow: hidden;
            margin-bottom: 1.4rem;
            box-shadow: 0 4px 18px rgba(0,0,0,0.18);
            line-height: 0;">
            <img src="data:image/png;base64,{_bg_b64}"
                 style="width:100%; height:auto; display:block; filter: brightness(0.88);" />
            <div style="
                position:absolute; inset:0;
                background: linear-gradient(180deg, rgba(10,30,60,0.05) 0%, rgba(10,30,60,0.10) 55%, rgba(10,30,60,0.60) 100%);"></div>
            <div style="
                position:absolute; bottom:0; left:0; right:0;
                padding: 14px 26px 18px; color:#ffffff; text-align:center; line-height:1.2;">
                <div style="font-size: 1.9rem; font-weight: 800; text-shadow: 0 2px 8px rgba(0,0,0,0.85);">
                    Demo Perhitungan Estimated Remaining Life (ERL) Aset Trafo Tenaga
                </div>
                <div style="font-size: 1.05rem; font-weight: 700; margin-top: 6px; text-shadow: 0 2px 8px rgba(0,0,0,0.85);">
                    Trafo Daya 150/20 kV &nbsp;|&nbsp; PT PLN (Persero) &times; ITB
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div style="text-align: center; margin-bottom: 1.0rem;">
        <div style="font-size: 1.3rem; font-weight: 700;">
            Putri Komala Dewi / 23224040
        </div>
        <div style="font-size: 1.0rem; font-weight: 600; color:#555; margin-top: 0.1rem;">
            Magister Teknik Elektro ITB &nbsp;&middot;&nbsp; Beyond kWh
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Latar belakang & narasi singkat simulasi ini", expanded=True):
    st.markdown(
        """
        **Konteks aset.** Simulasi ini menghitung *Estimated Remaining Life* (ERL) atau umur sisa
        **Trafo Tenaga 150/20 kV** pada sistem transmisi PT PLN (Persero).
        Trafo daya adalah aset paling kritis dan paling mahal di gardu induk, sehingga estimasi umur
        sisanya menjadi dasar penting untuk perencanaan pemeliharaan, penggantian, dan manajemen risiko aset.

        **Pada demo ini, saya menjelaskan perhitungan remaining life trafo dalam empat tahap utama.**

        1. Pertama, saya menentukan **baseline umur statistik** menggunakan parameter Weibull berdasarkan kelompok merek trafo.
        2. Kedua, saya menilai **Degradation Factor (DF)**, yaitu pengaruh kondisi operasi seperti beban, stress termal, fault, tegangan, dan frekuensi.
        3. Ketiga, saya menilai **Condition Factor (CF)**, yaitu kondisi internal trafo berdasarkan hasil diagnostik seperti DGA, furan, kualitas minyak, tan delta, serta IR/PI.
        4. Terakhir, kedua faktor tersebut saya gabungkan untuk menyesuaikan baseline Weibull sehingga diperoleh **remaining life akhir**.

        **Perbedaan versi ini:** input tidak lagi langsung berupa kategori *Good / Fair / Poor*, tetapi
        dimulai dari **nilai mentah (raw) hasil pengukuran**. Saat saya memasukkan nilainya, aplikasi otomatis
        menentukan kelasnya, persis seperti aturan klasifikasi yang saya pakai di notebook penelitian.
        """
    )


# =========================================================
# PEMILIH DATA SAMPEL ACAK (Q1 - Q4)
# =========================================================
SAMPLE_CSV = os.path.join(base_dir, "P1C_sample_80.csv")

# Pemetaan: key widget -> kolom CSV (untuk mengisi otomatis saat tombol kuadran ditekan)
# Catatan: beta/eta TIDAK di-map di sini; ditangani via kunci perantara _be_beta/_be_eta
CSV_MAP = {
    "pick_brand": "brand",
    "pick_age": "age_years",
    # DF
    "raw_thermal": "thermal_stress_mean",
    "raw_clf": "clf_mean",
    "raw_curimb": "current_imbalance_mean",
    "raw_loadmean": "load_factor_mean",
    "raw_loadmax": "load_factor_max",
    "raw_perctfc": "perct_tfc_month",
    "raw_tfcfreq": "tfc_freq",
    "raw_tfcraw": "tfc",
    "raw_pf": "pf_abs_mean",
    "raw_pfflow": "power_flow_type",
    "raw_vavg": "v_pu_avg_mean",
    "raw_vimb": "v_pu_imbalance_mean",
    "raw_fdev": "freq_dev_mean",
    "raw_fmax": "freq_max",
    "raw_fmin": "freq_min",
    # CF - DGA gas (ppm)
    "cf_dga_H2": "h2_hydrogen",
    "cf_dga_CH4": "ch4_methane",
    "cf_dga_C2H6": "c2h6_ethane",
    "cf_dga_C2H4": "c2h4_ethylene",
    "cf_dga_C2H2": "c2h2_acetylene",
    "cf_dga_CO": "co_carbon_monoxide",
    "cf_dga_CO2": "co2_carbon_dioxide",
    # CF - lainnya
    "cf_fal_raw": "2fal",
    "cf_bdv_raw": "bdv_breakdown_voltage_kv_per_2_5mm",
    "cf_moist_raw": "humidity_content_ppm",
    "cf_acid_raw": "nn_acid_number_mg_koh_per_g",
    "cf_ift_raw": "ift_interfacial_tension",
    "cf_color_raw": "color",
    "cf_td_raw": "tan_delta",
    "cf_ir_raw": "insulation_resistance",
    "cf_pi_raw": "polarization_index",
}

QUADRANT_LABELS = {
    "Q1": "Q1: Tua + Buruk",
    "Q2": "Q2: Tua + Baik",
    "Q3": "Q3: Baru + Buruk",
    "Q4": "Q4: Baru + Baik",
}
QUADRANT_DESC = {
    "Q1": "Aset tua dengan kondisi buruk",
    "Q2": "Aset tua dengan kondisi baik",
    "Q3": "Aset baru dengan kondisi buruk",
    "Q4": "Aset baru dengan kondisi baik",
}


@st.cache_data
def load_sample_df(path):
    df = pd.read_csv(path)
    df["brand"] = df["brand"].astype(str).str.strip().str.lower()
    return df


def apply_sample_to_state(row):
    """Tulis nilai sampel CSV ke session_state agar widget terisi otomatis."""
    for wkey, col in CSV_MAP.items():
        if col not in row.index:
            continue
        val = row[col]
        if pd.isna(val):
            continue
        if wkey == "pick_brand":
            b = str(val).strip().lower()
            if b in BRAND_PARAMS:
                st.session_state["pick_brand"] = b
                # Tulis ke kunci PERANTARA, bukan langsung ke key widget pick_beta/pick_eta
                # agar tidak memicu error "cannot be modified after widget is instantiated"
                st.session_state["_be_beta"] = float(BRAND_PARAMS[b]["beta"])
                st.session_state["_be_eta"]  = float(BRAND_PARAMS[b]["eta"])
        elif wkey in ("pick_beta", "pick_eta"):
            # Lewati — beta/eta sudah dihandle via pick_brand di atas
            pass
        elif wkey == "raw_pfflow":
            pft = str(val).strip().lower()
            opts = ["forward-lagging", "forward-leading", "reverse-lagging", "reverse-leading"]
            st.session_state[wkey] = pft if pft in opts else "forward-lagging"
        else:
            st.session_state[wkey] = float(val)
    # DGA delta & rate default OK saat ambil sampel (tidak ada di CSV cross-section)
    st.session_state["cf_dga_delta"] = "OK (≤ T3)"
    st.session_state["cf_dga_rate"]  = "OK (≤ T4)"


AGE_TUA_THRESHOLD = 25.0   # Tua: age_years >= 25
CF_BURUK_THRESHOLD = 0.5   # Buruk: condition_factor <= 0.5 (0-1, higher = better)


def pick_random_from_quadrant(qkey):
    try:
        df = load_sample_df(SAMPLE_CSV)
    except Exception as e:
        st.session_state["_sample_error"] = f"Gagal memuat CSV sampel: {e}"
        return
    label = QUADRANT_LABELS[qkey]
    is_tua = df["age_years"] >= AGE_TUA_THRESHOLD
    is_buruk = df["condition_factor"] <= CF_BURUK_THRESHOLD
    mask = {
        "Q1": is_tua & is_buruk,
        "Q2": is_tua & ~is_buruk,
        "Q3": ~is_tua & is_buruk,
        "Q4": ~is_tua & ~is_buruk,
    }[qkey]
    sub = df[mask]
    if len(sub) == 0:
        st.session_state["_sample_error"] = f"Tidak ada data untuk {label}."
        return
    row = sub.sample(1).iloc[0]
    apply_sample_to_state(row)
    st.session_state["_sample_info"] = (
        f"Memuat sampel acak dari **{label}** — "
        f"GI: {row.get('substation','?')}, aset {row.get('asset','?')}, "
        f"brand {str(row.get('brand','?')).upper()}, umur {row.get('age_years','?')} th."
    )
    st.session_state["_sample_error"] = None


st.markdown("### 🎲 Coba dengan data sampel nyata (80 unit, per kuadran)")
st.caption(
    "Klik salah satu kuadran untuk mengisi semua input secara otomatis dengan satu data acak dari "
    "dataset sampel (20 unit per kuadran). Kuadran membagi aset berdasarkan umur (tua/baru) dan kondisi (baik/buruk)."
)
qcols = st.columns(4)
for i, qk in enumerate(["Q1", "Q2", "Q3", "Q4"]):
    with qcols[i]:
        if st.button(f"🎲 {QUADRANT_LABELS[qk]}", key=f"btn_{qk}", use_container_width=True):
            pick_random_from_quadrant(qk)
        st.caption(QUADRANT_DESC[qk])

if st.session_state.get("_sample_error"):
    st.error(st.session_state["_sample_error"])
elif st.session_state.get("_sample_info"):
    st.success(st.session_state["_sample_info"])

st.divider()


# =========================================================
# INPUT 1: ASET & PARAMETER WEIBULL
# =========================================================
left, right = st.columns([1.0, 1.15])

with left:
    st.subheader("1) Input aset dan parameter Weibull")
    _brand_list = sorted(BRAND_PARAMS.keys())
    if "pick_brand" not in st.session_state:
        st.session_state["pick_brand"] = _brand_list[0]
    brand = st.selectbox("Pilih brand trafo", _brand_list, key="pick_brand")

    # Umur: baca dari state yang ditulis tombol kuadran (pick_age),
    # lalu hapus agar tidak konflik saat widget dirender (Streamlit >= 1.28)
    _init_age = float(st.session_state.pop("pick_age", st.session_state.get("_last_age", 20.0)))
    age_years = st.number_input("Umur aset saat ini (tahun)", min_value=0.0, max_value=80.0,
                                step=1.0, value=_init_age)
    st.session_state["_last_age"] = float(age_years)

    default_beta = BRAND_PARAMS[brand]["beta"]
    default_eta  = BRAND_PARAMS[brand]["eta"]

    # Tombol reset HARUS diproses SEBELUM widget beta/eta dirender
    # agar nilai _be_beta/_be_eta tersedia pada saat value= digunakan
    if st.button("↺ Set β & η ke nilai default brand ini", key="reset_be"):
        st.session_state["_be_beta"] = float(default_beta)
        st.session_state["_be_eta"]  = float(default_eta)

    # Ambil nilai untuk widget dari state override (tombol reset / tombol kuadran)
    # Pakai kunci "_be_beta"/"_be_eta" sebagai perantara, BUKAN key widget itu sendiri
    _init_beta = st.session_state.pop("_be_beta", None)
    _init_eta  = st.session_state.pop("_be_eta",  None)
    if _init_beta is None:
        _init_beta = st.session_state.get("_last_beta", float(default_beta))
    if _init_eta is None:
        _init_eta  = st.session_state.get("_last_eta",  float(default_eta))

    c1, c2 = st.columns(2)
    with c1:
        beta = st.number_input("Beta Weibull (β)", min_value=0.10, step=0.1,
                               format="%.4f", value=_init_beta)
    with c2:
        eta  = st.number_input("Eta Weibull (η)", min_value=0.10, step=0.1,
                               format="%.4f", value=_init_eta)

    # Simpan nilai terkini agar tersedia pada rerun berikutnya
    st.session_state["_last_beta"] = float(beta)
    st.session_state["_last_eta"]  = float(eta)

    if beta < 1:
        beta_note = "β < 1: pola kegagalan cenderung infant mortality."
    elif abs(beta - 1) < 1e-9:
        beta_note = "β = 1: laju kegagalan konstan."
    else:
        beta_note = "β > 1: pola kegagalan wear-out, artinya risiko naik seiring umur."
    st.info(f"Beta = {beta:.3f}, Eta = {eta:.3f} tahun. {beta_note}")
    st.caption(
        "β (beta) = bentuk kurva penuaan; η (eta) = skala umur karakteristik dalam tahun "
        "(umur saat ~63% populasi merek diperkirakan gagal). Keduanya berasal dari analisis Weibull per merek."
    )

with right:
    st.subheader("Visual kurva Weibull untuk brand terpilih")
    max_age = max(60.0, eta * 1.8)
    st.line_chart(weibull_reliability_curve(beta, eta, max_age), height=300)
    st.markdown(
        f"""
        **Cara membaca kurva ini:**
        - Sumbu horizontal = **umur aset**; sumbu vertikal = **reliability** (peluang aset masih bertahan).
        - Pada umur **0 tahun**, reliability = **1** (100%); makin tua, reliability turun.
        - Parameter **eta = {eta:.2f} tahun** adalah titik saat reliability Weibull mendekati **36.8%**.

        Kurva ini adalah **baseline statistik** per brand, sebelum dikoreksi DF dan CF.
        """
    )

st.divider()

# =========================================================
# CARA PENGISIAN
# =========================================================
with st.expander("📌 Cara mengisi nilai raw (baca dulu sebelum input) — klik untuk buka", expanded=True):
    st.markdown(
        """
        Pada bagian di bawah, **Anda hanya memasukkan angka/pilihan hasil pengukuran apa adanya (raw)**.
        Aplikasi akan **otomatis menampilkan kelas Good / Fair / Poor** di sebelah setiap input,
        memakai aturan klasifikasi (threshold) yang sama dengan yang saya gunakan di notebook penelitian.

        **Aturan umum membaca kelas (skor numerik):**

        | Kelas | Skor | Makna |
        |---|---|---|
        | 🟢 **Good** | 1.0 | Kondisi sehat / aman |
        | 🟡 **Fair** | 0.6 | Mulai menurun, perlu pemantauan |
        | 🔴 **Poor** | 0.2 | Kondisi buruk, perlu perhatian serius |

        **Tips pengisian:**
        - Nilai dalam **fraksi** ditulis sebagai desimal. Contoh imbalance **1.2%** ditulis **0.012**, bukan 1.2.
        - **Power Factor** ditulis sebagai magnitudo absolut, contoh **0.98**.
        - Untuk **frekuensi**, isi sesuai pembacaan meter dalam **Hz** (sistem 50 Hz).
        - **Condition Factor (CF)** sekarang juga **numerik raw**: konsentrasi gas DGA (ppm), 2-FAL (ppb),
          BDV (kV), tan δ (%), IR (MΩ), PI (rasio) — isi langsung dari hasil uji laboratorium.
        - Threshold lengkap tiap sub-metrik tetap bisa Anda lihat di tab **"Input Explanation & Justification"**.
        - Jika ragu, biarkan nilai default — semuanya sudah diisi contoh yang wajar.
        """
    )


# =========================================================
# INPUT 2: DEGRADATION FACTOR (RAW -> KELAS OTOMATIS)
# =========================================================
st.subheader("2) Input Degradation Factor (DF) — dari nilai raw operasi")
st.caption("Masukkan nilai mentah hasil pengukuran SCADA / operasi. Kelas Good/Fair/Poor muncul otomatis di kanan tiap input.")


def raw_row(label, default, fmt, classifier, key, help_text=None, minv=None, maxv=None, step=None):
    """Render satu baris: number_input + badge kelas otomatis."""
    col_in, col_cls = st.columns([2.4, 1.0])
    with col_in:
        kwargs = dict(format=fmt, key=key)
        # Jika key sudah ada di session_state (mis. diisi oleh tombol kuadran),
        # jangan kirim 'value' agar tidak bentrok; Streamlit pakai nilai state.
        if key not in st.session_state:
            kwargs["value"] = float(default)
        if minv is not None:
            kwargs["min_value"] = float(minv)
        if maxv is not None:
            kwargs["max_value"] = float(maxv)
        if step is not None:
            kwargs["step"] = float(step)
        if help_text:
            kwargs["help"] = help_text
        val = st.number_input(label, **kwargs)
    cls = classifier(val)
    with col_cls:
        st.markdown(
            f"<div style='padding-top: 1.9rem; text-align:center;'>{class_badge(cls)}</div>",
            unsafe_allow_html=True,
        )
    return val, cls


# ---- Pilar 1: Current & Load (bobot 0.60) ----
with st.expander("🔧 Pilar 1 — Current & Load  (bobot pilar = 0.60)", expanded=True):
    st.caption("Pilar paling dominan: paling dekat dengan rugi I²R, hot-spot, dan percepatan aging harian.")
    thermal_v, thermal_c = raw_row(
        "Thermal Stress Index", 0.30, "%.3f", class_thermal_stress, "raw_thermal",
        "Good ≤ 0.25 | Fair ≤ 0.81 | Poor > 0.81", minv=0.0, step=0.01)
    clf_v, clf_c = raw_row(
        "Current Load Factor (rata-rata, p.u.)", 0.60, "%.3f", class_clf_mean, "raw_clf",
        "Good ≤ 0.50 | Fair ≤ 0.90 | Poor > 0.90", minv=0.0, step=0.01)
    curimb_v, curimb_c = raw_row(
        "Current Imbalance (fraksi, 0.05 = 5%)", 0.030, "%.3f", class_current_imbalance, "raw_curimb",
        "Good ≤ 0.025 | Fair ≤ 0.10 | Poor > 0.10", minv=0.0, step=0.005)
    st.markdown("**Load Overall** dihitung dari load factor rata-rata dan puncak:")
    loadmean_v, loadmean_c = raw_row(
        "Load Factor rata-rata (p.u.)", 0.60, "%.3f", class_load_factor_mean, "raw_loadmean",
        "Good ≤ 0.50 | Fair ≤ 0.90 | Poor > 0.90", minv=0.0, step=0.01)
    loadmax_v, loadmax_c = raw_row(
        "Load Factor puncak / max (p.u.)", 0.85, "%.3f", class_load_factor_max, "raw_loadmax",
        "Good ≤ 0.90 | Fair ≤ 1.05 | Poor > 1.05. Catatan: jika rata-rata Good tapi puncak > 1.10 → Load Overall = Poor",
        minv=0.0, step=0.01)
    load_overall_c = class_load_overall(loadmean_c, loadmax_c, loadmax_v)
    st.markdown(
        f"➡️ **Load Overall (gabungan mean & max): {class_badge(load_overall_c)}**",
        unsafe_allow_html=True,
    )
    df_p_current_load = df_pillar_current_load(thermal_c, clf_c, curimb_c, load_overall_c)
    st.markdown(f"**Skor pilar Current & Load = {df_p_current_load:.3f}**")

# ---- Pilar 2: Through Fault (bobot 0.20) ----
with st.expander("🔧 Pilar 2 — Through Fault  (bobot pilar = 0.20)", expanded=False):
    st.caption("Gangguan melalui (through-fault) jarang terjadi, tetapi saat terjadi dampak mekaniknya signifikan. Kelas akhir = worst-of dari tiga sub-metrik.")
    perctfc_v, perctfc_c = raw_row(
        "Percent TFC per Month (%)", 0.5, "%.2f", class_perct_tfc, "raw_perctfc",
        "Good < 1% | Fair ≤ 10% | Poor > 10%", minv=0.0, step=0.5)
    tfcfreq_v, tfcfreq_c = raw_row(
        "TFC Frequency (event/bulan)", 0.0, "%.0f", class_tfc_freq, "raw_tfcfreq",
        "Good = 0 | Fair ≤ 2 | Poor ≥ 3", minv=0.0, step=1.0)
    tfcraw_v, tfcraw_c = raw_row(
        "TFC raw (kA²·s)", 2.0, "%.2f", class_tfc_raw, "raw_tfcraw",
        "Good < 5 | Fair ≤ 20 | Poor > 20", minv=0.0, step=1.0)
    tfc_overall_c = worst_of([perctfc_c, tfcfreq_c, tfcraw_c])
    df_p_tfc = score_of(tfc_overall_c)
    st.markdown(
        f"➡️ **Through Fault overall (worst-of): {class_badge(tfc_overall_c)}** — skor pilar = {df_p_tfc:.3f}",
        unsafe_allow_html=True,
    )

# ---- Pilar 3: Power Factor (bobot 0.10) ----
with st.expander("🔧 Pilar 3 — Power Factor  (bobot pilar = 0.10)", expanded=False):
    st.caption("Magnitudo PF diklasifikasikan dulu, lalu dimodifikasi oleh arah aliran daya (flow type).")
    pf_v, pf_base_c = raw_row(
        "Power Factor magnitude (|PF|)", 0.99, "%.3f", pf_magnitude_class, "raw_pf",
        "Good ≥ 0.98 | Fair ≥ 0.95 | Poor < 0.95", minv=0.0, maxv=1.0, step=0.005)
    pf_flow = st.selectbox(
        "Power Flow Type (modifier)",
        ["forward-lagging", "forward-leading", "reverse-lagging", "reverse-leading"],
        index=0,
        help="reverse-lagging menaikkan severity bila PF<0.98; reverse-leading selalu menaikkan satu tingkat.",
        key="raw_pfflow",
    )
    pf_final_c = apply_pf_flow_modifier(pf_base_c, pf_flow)
    df_p_pf = score_of(pf_final_c)
    st.markdown(
        f"➡️ **PF magnitude: {class_badge(pf_base_c)} → setelah modifier flow: {class_badge(pf_final_c)}** — skor pilar = {df_p_pf:.3f}",
        unsafe_allow_html=True,
    )

# ---- Pilar 4: Voltage (bobot 0.05) ----
with st.expander("🔧 Pilar 4 — Voltage  (bobot pilar = 0.05)", expanded=False):
    st.caption("Internal: tegangan rata-rata (0.3) dan imbalance tegangan (0.7).")
    vavg_v, vavg_c = raw_row(
        "Average Voltage (p.u.)", 1.00, "%.3f", class_v_pu_avg, "raw_vavg",
        "Good 0.99–1.04 | Fair 0.97–<0.99 atau >1.04–1.05 | Poor <0.97 atau >1.05",
        minv=0.80, maxv=1.20, step=0.005)
    vimb_v, vimb_c = raw_row(
        "Voltage Imbalance (fraksi, 0.01 = 1%)", 0.008, "%.3f", class_v_pu_imbalance, "raw_vimb",
        "Good ≤ 0.01 | Fair ≤ 0.025 | Poor > 0.025", minv=0.0, step=0.002)
    df_p_voltage = df_pillar_voltage(vavg_c, vimb_c)
    st.markdown(f"➡️ **Skor pilar Voltage = {df_p_voltage:.3f}**")

# ---- Pilar 5: Frequency (bobot 0.05) ----
with st.expander("🔧 Pilar 5 — Frequency  (bobot pilar = 0.05)", expanded=False):
    st.caption("Sistem 50 Hz. Kelas akhir = worst-of dari deviasi rata-rata, frekuensi maksimum, dan minimum.")
    fdev_v, fdev_c = raw_row(
        "Freq Deviation rata-rata (Hz)", 0.03, "%.3f", class_freq_dev_mean, "raw_fdev",
        "Good ≤ 0.05 | Fair ≤ 0.10 | Poor > 0.10", minv=0.0, step=0.01)
    fmax_v, fmax_c = raw_row(
        "Freq Max (Hz)", 50.20, "%.2f", class_freq_max, "raw_fmax",
        "Good ≤ 50.30 | Fair ≤ 50.50 | Poor > 50.50", minv=49.0, maxv=51.5, step=0.05)
    fmin_v, fmin_c = raw_row(
        "Freq Min (Hz)", 49.80, "%.2f", class_freq_min, "raw_fmin",
        "Good ≥ 49.70 | Fair ≥ 49.50 | Poor < 49.50", minv=48.5, maxv=51.0, step=0.05)
    freq_overall_c = worst_of([fdev_c, fmax_c, fmin_c])
    df_p_frequency = score_of(freq_overall_c)
    st.markdown(
        f"➡️ **Frequency overall (worst-of): {class_badge(freq_overall_c)}** — skor pilar = {df_p_frequency:.3f}",
        unsafe_allow_html=True,
    )

# ---- Gabungkan pilar DF ----
_df_parts = [
    (df_p_current_load, DF_TOP_WEIGHTS["Current & Load"]),
    (df_p_tfc, DF_TOP_WEIGHTS["Through Fault"]),
    (df_p_pf, DF_TOP_WEIGHTS["Power Factor"]),
    (df_p_voltage, DF_TOP_WEIGHTS["Voltage"]),
    (df_p_frequency, DF_TOP_WEIGHTS["Frequency"]),
]
_num = sum(s * w for s, w in _df_parts if pd.notna(s))
_den = sum(w for s, w in _df_parts if pd.notna(s))
DF = max(0.0, min(1.0, _num / _den)) if _den > 0 else np.nan

df_pillar_scores = {
    "Current & Load": df_p_current_load,
    "Through Fault": df_p_tfc,
    "Power Factor": df_p_pf,
    "Voltage": df_p_voltage,
    "Frequency": df_p_frequency,
}


# =========================================================
# INPUT 3: CONDITION FACTOR (RAW NUMERIK -> KELAS/SKOR OTOMATIS)
# =========================================================
st.subheader("3) Input Condition Factor (CF) — dari nilai raw hasil uji diagnostik")
st.caption("Masukkan angka mentah hasil pengukuran laboratorium (konsentrasi gas ppm, BDV kV, 2-FAL ppb, tan δ, IR MΩ, PI). Kelas/skor muncul otomatis di kanan, sesuai threshold standar di notebook penelitian.")


# ---- Pilar A: DGA (bobot 0.30) — input konsentrasi gas (ppm) ----
with st.expander("🧪 Pilar A — DGA / Dissolved Gas Analysis  (bobot pilar = 0.30)", expanded=True):
    st.caption(
        "Input = konsentrasi gas terlarut (ppm) hasil uji DGA. Tiap gas dibandingkan dengan ambang IEEE C57.104 "
        "(sisi O₂/N₂ > 0.2). Level status DGA = kondisi terburuk (worst-of) dari semua gas. "
        "Badge di kanan menunjukkan kelas tiap gas (Good = ≤T1, Fair = T1–T2, Poor = >T2)."
    )

    # key widget stabil agar bisa diisi otomatis oleh tombol kuadran
    _gas_keys = {
        "H2 (Hidrogen)": "cf_dga_H2",
        "CH4 (Metana)": "cf_dga_CH4",
        "C2H6 (Etana)": "cf_dga_C2H6",
        "C2H4 (Etilena)": "cf_dga_C2H4",
        "C2H2 (Asetilena)": "cf_dga_C2H2",
        "CO (Karbon Monoksida)": "cf_dga_CO",
        "CO2 (Karbon Dioksida)": "cf_dga_CO2",
    }
    _gas_defaults = {
        "H2 (Hidrogen)": 20.0, "CH4 (Metana)": 10.0, "C2H6 (Etana)": 8.0,
        "C2H4 (Etilena)": 25.0, "C2H2 (Asetilena)": 0.0, "CO (Karbon Monoksida)": 300.0,
        "CO2 (Karbon Dioksida)": 3000.0,
    }

    dga_gas_codes = []
    for gas, (t1, t2) in DGA_T1_T2.items():
        # classifier mengembalikan kode level (≤ T1 / T1 - T2 / > T2) lalu dipetakan ke Good/Fair/Poor untuk badge
        gv, gcode = raw_row(
            f"{gas} — ppm", _gas_defaults.get(gas, 0.0), "%.2f",
            lambda v, _t1=t1, _t2=t2: dga_level_to_class(class_dga_gas(v, _t1, _t2)),
            _gas_keys[gas],
            f"≤ T1 ({t1}) Good | T1–T2 (≤{t2}) Fair | > T2 (>{t2}) Poor", minv=0.0, step=1.0)
        # gcode di sini sudah Good/Fair/Poor; konversi balik ke kode level untuk worst-of
        code = {"Good": "≤ T1", "Fair": "T1 - T2", "Poor": "> T2"}[gcode]
        dga_gas_codes.append(code)

    level_dga_c = worst_of_dga(dga_gas_codes)  # "≤ T1" / "T1 - T2" / "> T2"
    level_class = dga_level_to_class(level_dga_c)
    st.markdown(
        f"➡️ **Level DGA (worst-of semua gas): {class_badge(level_class)}** &nbsp; (status: {level_dga_c})",
        unsafe_allow_html=True,
    )

    st.markdown("**Status tren DGA (Delta & Rate)** — pilih sesuai hasil pengamatan antar periode:")
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        if "cf_dga_delta" not in st.session_state:
            st.session_state["cf_dga_delta"] = "OK (≤ T3)"
        dga_delta = st.selectbox(
            "Delta DGA (perubahan antar bulan)",
            ["OK (≤ T3)", "> T3 (naik signifikan)"],
            key="cf_dga_delta",
            help="OK = perubahan gas masih di bawah ambang T3. > T3 = ada lonjakan gas antar periode.")
    with dcol2:
        if "cf_dga_rate" not in st.session_state:
            st.session_state["cf_dga_rate"] = "OK (≤ T4)"
        dga_rate = st.selectbox(
            "Rate DGA (laju kenaikan)",
            ["OK (≤ T4)", "> T4 (laju tinggi)"],
            key="cf_dga_rate",
            help="OK = laju kenaikan gas masih wajar. > T4 = laju kenaikan melewati ambang T4.")

    st.caption("Delta & Rate idealnya dihitung dari data deret waktu. Pada demo ini Anda bisa memilih sendiri "
               "statusnya. Saat memuat data sampel kuadran, keduanya otomatis diset OK (data sampel bersifat cross-section).")

    # composite diturunkan dari level gas (ringkasan konservatif)
    comp_status = "Status 1" if level_dga_c == "≤ T1" else ("Status 2" if level_dga_c == "T1 - T2" else "Status 3")
    cf_p_dga = pillar_dga(level_dga_c, dga_delta, dga_rate, comp_status)
    st.markdown(f"**Skor pilar DGA = {cf_p_dga:.3f}**")

# ---- Pilar B: Furan (bobot 0.30) — input 2-FAL (ppb) ----
with st.expander("🧪 Pilar B — Furan / 2-FAL  (bobot pilar = 0.30)", expanded=False):
    st.caption("Input = konsentrasi 2-FAL dalam minyak (ppb). Indikator kesehatan kertas isolasi (selulosa), penentu utama umur trafo. Threshold kebijakan PLN.")
    _fal_kwargs = dict(min_value=0.0, step=50.0, key="cf_fal_raw",
                       help="Normal <473 | Accelerated <2197 | Hazard <3564 | High Risk <4919 | End of Life ≥4919")
    if "cf_fal_raw" not in st.session_state:
        _fal_kwargs["value"] = 150.0
    fal_v = st.number_input("2-FAL dalam minyak (ppb)", **_fal_kwargs)
    furan_label = class_2fal(fal_v)
    cf_p_furan = pillar_furan(furan_label)
    fcolor = {"Normal": "#2ca02c", "Accelerated": "#9acd32", "Hazard Zone": "#e6a700",
              "High Risk": "#e8590c", "End of Expected Life": "#d62728"}.get(furan_label, "#888")
    st.markdown(
        f"➡️ Status 2-FAL: <span style='background:{fcolor};color:#fff;padding:2px 10px;border-radius:10px;font-weight:700;'>{furan_label}</span> "
        f"— skor pilar = **{cf_p_furan:.3f}**",
        unsafe_allow_html=True,
    )

# ---- Pilar C: Oil Characteristic (bobot 0.15) — input nilai uji minyak ----
with st.expander("🧪 Pilar C — Oil Characteristic  (bobot pilar = 0.15)", expanded=False):
    st.caption("Input = hasil uji fisik-kimia minyak (IEC 60422 Kategori B + kebijakan PLN). Bobot internal: BDV 0.30, Moisture 0.30, Acid 0.20, IFT 0.15, Color 0.05.")
    bdv_v, bdv_c = raw_row(
        "BDV / Breakdown Voltage (kV @ 2.5 mm)", 60.0, "%.1f", class_bdv, "cf_bdv_raw",
        "Good > 50 | Fair 40–50 | Poor < 40", minv=0.0, step=1.0)
    moist_v, moist_c = raw_row(
        "Moisture / Water content (ppm)", 12.0, "%.1f", class_moisture, "cf_moist_raw",
        "Good < 20 | Fair 20–30 | Poor > 30", minv=0.0, step=1.0)
    acid_v, acid_c = raw_row(
        "Acid Number (mg KOH/g)", 0.05, "%.3f", class_acid, "cf_acid_raw",
        "Good < 0.10 | Fair 0.10–0.20 | Poor > 0.20", minv=0.0, step=0.01)
    ift_v, ift_c = raw_row(
        "IFT / Interfacial Tension (mN/m)", 35.0, "%.1f", class_ift, "cf_ift_raw",
        "Good > 28 | Fair 22–28 | Poor < 22 (inhibited oil)", minv=0.0, step=1.0)
    color_v, color_c = raw_row(
        "Color (skala ISO 2049)", 1.5, "%.1f", class_color, "cf_color_raw",
        "Good ≤ 3.5 | Poor > 3.5 (kebijakan PLN)", minv=0.0, maxv=8.0, step=0.5)
    cf_p_oil = pillar_oil(bdv_c, moist_c, acid_c, ift_c, color_c)
    st.markdown(f"**Skor pilar Oil Characteristic = {cf_p_oil:.3f}**")

# ---- Pilar D: Tan Delta (bobot 0.15) — input nilai tan δ ----
with st.expander("🧪 Pilar D — Tan Delta  (bobot pilar = 0.15)", expanded=False):
    st.caption("Input = nilai tan δ (rugi dielektrik, dalam %). Kelas dasar (ABS) per kebijakan PLN.")
    td_v, td_c = raw_row(
        "Tan Delta (%)", 0.30, "%.3f", class_tandelta_raw, "cf_td_raw",
        "Good < 0.5 | Fair 0.5–1.0 | Poor > 1.0", minv=0.0, step=0.05)
    cf_p_tandelta = pillar_tandelta(tandelta_label_from_class(td_c))
    st.markdown(f"➡️ **Kelas tan δ: {class_badge(td_c)}** — skor pilar = {cf_p_tandelta:.3f}", unsafe_allow_html=True)

# ---- Pilar E: IR / PI (bobot 0.10) — input IR (MΩ) & PI (ratio) ----
with st.expander("🧪 Pilar E — IR / PI (Insulation Resistance & Polarization Index)  (bobot pilar = 0.10)", expanded=False):
    st.caption("Input = nilai uji isolasi: IR dalam MΩ dan PI sebagai rasio. Bobot internal: IR 0.30 · PI 0.70.")
    ir_v, ir_c = raw_row(
        "Insulation Resistance (MΩ)", 2000.0, "%.0f", class_ir_raw, "cf_ir_raw",
        "Good > 1000 | Fair ≤ 1000 | Poor ≤ 500 | Critical ≤ 100", minv=0.0, step=50.0)
    pi_v, pi_c = raw_row(
        "Polarization Index (rasio)", 1.8, "%.2f", class_pi_raw, "cf_pi_raw",
        "Good > 2.0 | Fair ≤ 2.0 | Questionable ≤ 1.25 | Poor ≤ 1.1 | Dangerous < 1.0", minv=0.0, step=0.05)
    cf_p_ir = pillar_ir(ir_c, pi_c)
    st.markdown(
        f"➡️ **IR: {class_badge(ir_c)} · PI: {class_badge(pi_c)}** — skor pilar = {cf_p_ir:.3f}",
        unsafe_allow_html=True,
    )

# ---- Gabungkan pilar CF ----
_cf_parts = [
    (cf_p_dga, CF_TOP_WEIGHTS["DGA"]),
    (cf_p_furan, CF_TOP_WEIGHTS["Furan"]),
    (cf_p_oil, CF_TOP_WEIGHTS["Oil Characteristic"]),
    (cf_p_tandelta, CF_TOP_WEIGHTS["Tan Delta"]),
    (cf_p_ir, CF_TOP_WEIGHTS["IR / PI"]),
]
_cnum = sum(s * w for s, w in _cf_parts if pd.notna(s))
_cden = sum(w for s, w in _cf_parts if pd.notna(s))
CF = max(0.0, min(1.0, _cnum / _cden)) if _cden > 0 else np.nan

cf_pillar_scores = {
    "DGA": cf_p_dga,
    "Furan": cf_p_furan,
    "Oil Characteristic": cf_p_oil,
    "Tan Delta": cf_p_tandelta,
    "IR / PI": cf_p_ir,
}

st.divider()


# =========================================================
# PERHITUNGAN AKHIR
# =========================================================
F = DF * CF if pd.notna(DF) and pd.notna(CF) else np.nan
eta_eff = eta * F if pd.notna(F) else np.nan
erl_baseline = weibull_mrl(age_years, beta, eta)
erl_adjusted = weibull_mrl(age_years, beta, eta_eff) if pd.notna(eta_eff) and eta_eff > 0 else np.nan


def contrib_table(pillar_scores, weights, name_col):
    rows = []
    for k, w in weights.items():
        s = pillar_scores.get(k, np.nan)
        c = s * w if pd.notna(s) else np.nan
        rows.append({name_col: k, "Bobot": w, "Skor pilar": round(s, 4) if pd.notna(s) else np.nan,
                     "Kontribusi": round(c, 4) if pd.notna(c) else np.nan})
    return pd.DataFrame(rows)


tab1, tab2, tab3 = st.tabs([
    "Deterministic Result",
    "Input Explanation & Justification",
    "Uncertainty / Monte Carlo Result",
])

with tab1:
    st.subheader("Hasil utama (deterministik)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("DF", f"{DF:.3f}" if pd.notna(DF) else "NaN")
    m2.metric("CF", f"{CF:.3f}" if pd.notna(CF) else "NaN")
    m3.metric("F = DF × CF", f"{F:.3f}" if pd.notna(F) else "NaN")
    m4.metric("Eta efektif", f"{eta_eff:.2f} th" if pd.notna(eta_eff) else "NaN")
    m5.metric("ERL akhir", f"{erl_adjusted:.2f} th" if pd.notna(erl_adjusted) else "NaN")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ringkasan hasil**")

        def _fmt(x, nd=4):
            return f"{x:.{nd}f}" if pd.notna(x) else "NaN"

        compare_df = pd.DataFrame({
            "Item": ["Brand", "Umur aset", "Beta", "Eta awal", "ERL baseline", "DF", "CF", "F", "Eta efektif", "ERL akhir"],
            "Nilai": [
                brand.upper(), _fmt(age_years, 2), _fmt(beta, 4), _fmt(eta, 4),
                _fmt(erl_baseline, 4), _fmt(DF, 4), _fmt(CF, 4), _fmt(F, 4),
                _fmt(eta_eff, 4), _fmt(erl_adjusted, 4),
            ],
            "Keterangan singkat": [
                "Merek trafo yang dipilih",
                "Usia aset saat ini (tahun)",
                "β — bentuk kurva penuaan (β>1 = makin tua makin berisiko)",
                "η awal — skala umur statistik merek, sebelum dikoreksi kondisi",
                "Umur sisa dari statistik merek saja (belum lihat kondisi aset)",
                "Degradation Factor — nilai kondisi operasi (0–1)",
                "Condition Factor — nilai kondisi diagnostik (0–1)",
                "Faktor kesehatan total = DF × CF",
                "η efektif = η × F, yaitu η setelah dikoreksi kondisi aset",
                "Umur sisa FINAL aset ini, sudah memperhitungkan DF & CF",
            ],
        })
        st.dataframe(compare_df, use_container_width=True, hide_index=True)
        st.caption(
            "Ringkasnya: **ERL baseline** = perkiraan dari merek saja; **ERL akhir** = setelah kondisi nyata "
            "aset (DF & CF) ikut diperhitungkan. **η awal** murni statistik, **η efektif** sudah dikoreksi kondisi."
        )

    with c2:
        if pd.notna(erl_baseline) and pd.notna(erl_adjusted):
            delta = erl_adjusted - erl_baseline
            if delta >= 0:
                st.success(f"Kondisi aset membuat ERL naik {delta:.2f} tahun dibanding baseline statistik.")
            else:
                st.error(f"Kondisi aset menurunkan ERL sebesar {abs(delta):.2f} tahun dibanding baseline statistik.")
            st.markdown(
                f"""
                **Interpretasi:**

                Untuk aset merek **{brand.upper()}** umur **{age_years:.0f} tahun**,
                baseline Weibull menunjukkan umur sisa sekitar **{erl_baseline:.2f} tahun**.

                Setelah dikoreksi dengan **DF = {DF:.3f}** (kondisi operasi) dan
                **CF = {CF:.3f}** (kondisi diagnostik), diperoleh **faktor kesehatan total F = {F:.3f}**.
                Faktor ini menyesuaikan parameter menjadi **eta efektif {eta_eff:.2f} tahun**,
                sehingga **remaining life akhir = {erl_adjusted:.2f} tahun**.
                """
            )

    st.markdown("### Tabel kontribusi bobot pilar")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Kontribusi DF**")
        st.dataframe(contrib_table(df_pillar_scores, DF_TOP_WEIGHTS, "Pilar DF"), use_container_width=True, hide_index=True)
    with c4:
        st.markdown("**Kontribusi CF**")
        st.dataframe(contrib_table(cf_pillar_scores, CF_TOP_WEIGHTS, "Pilar CF"), use_container_width=True, hide_index=True)

    with st.expander("📖 Arti istilah pada tabel ringkasan (bahasa sederhana)", expanded=False):
        st.markdown(
            """
            - **Beta (β) — bentuk kurva penuaan.** Menggambarkan *pola* kegagalan seiring umur.
              β < 1 berarti kerusakan dini (infant mortality); β = 1 laju kegagalan konstan;
              **β > 1 berarti wear-out** — makin tua makin besar risikonya. Trafo umumnya β > 1.
            - **Eta (η) — skala umur karakteristik (tahun).** Umur saat sekitar **63%** populasi merek itu
              diperkirakan sudah gagal (reliability turun ke ~36.8%). Makin besar η, makin "awet" merek secara statistik.
            - **Eta awal (η) — nilai η murni dari statistik Weibull merek**, *sebelum* dikoreksi kondisi aset.
              Ini titik awal sebelum mempertimbangkan kondisi operasi & diagnostik.
            - **ERL baseline — umur sisa hanya berdasarkan statistik merek.** Dihitung dari β dan η awal pada umur aset
              sekarang, **belum** memperhitungkan kondisi nyata trafo. Ibarat "rata-rata kelompok".
            - **Eta efektif (η_eff) — η yang sudah dikoreksi kondisi aset.** Dihitung η_eff = η × F.
              Jika kondisi aset kurang baik (F kecil), η_eff mengecil, sehingga umur sisa ikut turun.
            - **ERL akhir — umur sisa final aset ini.** Dihitung dari β dan **η efektif** pada umur sekarang.
              Inilah hasil utama: umur sisa yang **sudah disesuaikan** dengan kondisi operasi (DF) dan diagnostik (CF).

            Singkatnya: **ERL baseline** = perkiraan dari merek saja; **ERL akhir** = perkiraan setelah
            kondisi aktual aset ikut diperhitungkan. Selisih keduanya menunjukkan seberapa besar kondisi aset
            menaikkan atau menurunkan umur sisa dibanding rata-rata mereknya.
            """
        )

    st.markdown("### Rumus utama")
    st.markdown(
        "Pada kerangka ini, **ERL (Estimated Remaining Life) dihitung melalui formula "
        "*Mean Residual Life* (MRL)** dari distribusi Weibull. Jadi nilai MRL itulah yang menjadi ERL aset "
        "(**ERL = MRL**), yaitu rata-rata sisa umur dengan syarat aset sudah bertahan sampai umur sekarang."
    )
    st.latex(r"F = DF \times CF")
    st.latex(r"\eta_{eff} = \eta \cdot F^{1/\beta}")
    st.latex(r"\mathrm{ERL}(t) = \mathrm{MRL}(t) = \frac{\eta_{eff}}{\beta} \, e^{(t/\eta_{eff})^\beta}\,\Gamma\!\left(\frac{1}{\beta},\left(\frac{t}{\eta_{eff}}\right)^\beta\right)")
    st.caption(
        "Keterangan: t = umur aset sekarang, β = bentuk kurva Weibull, η_eff = skala umur setelah dikoreksi kondisi, "
        "Γ(·,·) = fungsi gamma tak lengkap. Untuk ERL baseline, η_eff diganti dengan η awal (tanpa koreksi F)."
    )

with tab2:
    st.subheader("Penjelasan input, threshold, dan justifikasi bobot")
    st.markdown(
        """
        Tab ini berfungsi sebagai **referensi threshold**. Pada versi demo ini input sudah berupa
        **nilai raw** yang otomatis diklasifikasikan. Tabel di bawah menunjukkan aturan (threshold) yang dipakai
        untuk memetakan nilai raw → kelas Good/Fair/Poor, persis seperti di notebook penelitian.
        """
    )

    img_col1, img_col2 = st.columns(2)
    img_df = os.path.join(base_dir, "Degradation Factor.png")
    img_cf = os.path.join(base_dir, "Condition Factor.png")
    with img_col1:
        if os.path.exists(img_df):
            st.image(img_df, caption="Struktur bobot Degradation Factor", use_container_width=True)
    with img_col2:
        if os.path.exists(img_cf):
            st.image(img_cf, caption="Struktur bobot Condition Factor", use_container_width=True)

    st.markdown("## A. Threshold Degradation Factor (DF)")
    df_thresholds = pd.DataFrame([
        ["Current & Load", "Thermal Stress Index", "≤ 0.25", "> 0.25 – ≤ 0.81", "> 0.81"],
        ["Current & Load", "Current Load Factor", "≤ 0.50", "> 0.50 – ≤ 0.90", "> 0.90"],
        ["Current & Load", "Current Imbalance", "≤ 2.5% (0.025)", "≤ 10% (0.10)", "> 10%"],
        ["Current & Load", "Load Factor mean", "≤ 0.50", "≤ 0.90", "> 0.90"],
        ["Current & Load", "Load Factor max", "≤ 0.90", "≤ 1.05", "> 1.05 (atau >1.10 → Poor)"],
        ["Through Fault", "Percent TFC/Month", "< 1%", "1% – 10%", "> 10%"],
        ["Through Fault", "TFC Frequency", "0 event/bln", "1 – 2 event/bln", "≥ 3 event/bln"],
        ["Through Fault", "TFC raw (kA²·s)", "< 5", "5 – 20", "> 20"],
        ["Power Factor", "PF magnitude", "≥ 0.98", "0.95 – < 0.98", "< 0.95"],
        ["Voltage", "Average Voltage (p.u.)", "0.99 – 1.04", "0.97–<0.99 / >1.04–1.05", "< 0.97 / > 1.05"],
        ["Voltage", "Voltage Imbalance", "≤ 1% (0.01)", "≤ 2.5% (0.025)", "> 2.5%"],
        ["Frequency", "Freq Deviation mean", "≤ 0.05 Hz", "≤ 0.10 Hz", "> 0.10 Hz"],
        ["Frequency", "Freq Max", "≤ 50.30 Hz", "≤ 50.50 Hz", "> 50.50 Hz"],
        ["Frequency", "Freq Min", "≥ 49.70 Hz", "≥ 49.50 Hz", "< 49.50 Hz"],
    ], columns=["Pilar", "Sub-metrik", "Good", "Fair", "Poor"])
    st.table(df_thresholds)

    st.markdown("**Bobot pilar DF:** Current & Load 0.60 · Through Fault 0.20 · Power Factor 0.10 · Voltage 0.05 · Frequency 0.05")
    st.markdown("**Bobot internal Current & Load:** Thermal 0.40 · CLF 0.20 · Current Imbalance 0.20 · Load Overall 0.20. **Voltage:** v_avg 0.30 · v_imbalance 0.70.")

    st.markdown("## B. Threshold Condition Factor (CF) — nilai raw")
    cf_thresholds = pd.DataFrame([
        ["DGA", "Konsentrasi gas (ppm) vs IEEE C57.104", "≤ T1 → 1.0", "T1–T2 → 0.6", "> T2 → 0.2"],
        ["Furan", "2-FAL (ppb)", "Normal <473 →1.0 / Accel <2197 →0.8", "Hazard <3564 → 0.4", "High Risk <4919 →0.1 / EoL ≥4919 →0.0"],
        ["Oil — BDV", "Breakdown Voltage (kV @2.5mm)", "> 50", "40 – 50", "< 40"],
        ["Oil — Moisture", "Water content (ppm)", "< 20", "20 – 30", "> 30"],
        ["Oil — Acid", "Acid number (mg KOH/g)", "< 0.10", "0.10 – 0.20", "> 0.20"],
        ["Oil — IFT", "Interfacial tension (mN/m)", "> 28", "22 – 28", "< 22"],
        ["Oil — Color", "ISO 2049 (kebijakan PLN)", "≤ 3.5", "—", "> 3.5"],
        ["Tan Delta", "Nilai tan δ (%)", "< 0.5", "0.5 – 1.0", "> 1.0"],
        ["IR", "Insulation Resistance (MΩ)", "> 1000", "≤ 1000 (Poor ≤500)", "Critical ≤ 100"],
        ["PI", "Polarization Index (rasio)", "> 2.0", "≤ 2.0 (Quest ≤1.25)", "Poor ≤1.1 / Danger <1.0"],
    ], columns=["Pilar / Uji", "Parameter raw", "Good / tinggi", "Fair / menengah", "Poor / rendah"])
    st.table(cf_thresholds)

    st.markdown("**Bobot pilar CF:** DGA 0.30 · Furan 0.30 · Oil 0.15 · Tan Delta 0.15 · IR/PI 0.10")
    st.markdown("**Bobot internal Oil:** BDV 0.30 · Moisture 0.30 · Acid 0.20 · IFT 0.15 · Color 0.05. **IR/PI:** IR 0.30 · PI 0.70. **DGA:** level gas (worst-of) jadi penentu utama; delta & rate butuh deret waktu.")

    st.info(
        "Saat presentasi, bagian ini saya jelaskan dari level pilar dulu, lalu turun ke sub-metrik dan threshold-nya. "
        "Pada demo, setiap nilai raw langsung diklasifikasikan ke Good/Fair/Poor (atau skor numerik), lalu diagregasi "
        "sesuai bobot menjadi satu nilai faktor CF."
    )

with tab3:
    st.subheader("Uncertainty / Monte Carlo Result")
    st.markdown(
        """
        **Pada bagian ini saya menunjukkan sisi ketidakpastian dari hasil remaining life.**

        Jika pada tab Deterministic saya menampilkan satu nilai hasil perhitungan,
        maka pada tab ini saya menunjukkan bahwa nilai tersebut sebenarnya memiliki **rentang kemungkinan**,
        karena parameter Weibull, faktor degradasi, dan faktor kondisi tidak sepenuhnya pasti.
        """
    )

    mc_cfg = MC_DEFAULTS.copy()
    with st.expander("Penjelasan setingan Monte Carlo", expanded=False):
        st.dataframe(mc_input_explanation_df(), use_container_width=True, hide_index=True)
        st.caption("Default di atas mengikuti pendekatan yang saya gunakan di notebook.")

    mc_result = run_monte_carlo(age_years, beta, eta, DF, CF, mc_cfg)

    if mc_result is None:
        st.warning("Monte Carlo belum dapat dihitung karena ada input yang tidak valid.")
    else:
        p10 = mc_result["p10"]
        p50 = mc_result["p50"]
        p90 = mc_result["p90"]
        width = p50 - p10  # << lebar interval = P50 - P10
        det_val = erl_adjusted  # nilai deterministik

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Deterministik", f"{det_val:.2f} th" if pd.notna(det_val) else "NaN")
        m2.metric("P10", f"{p10:.2f} th")
        m3.metric("P50", f"{p50:.2f} th")
        m4.metric("P90", f"{p90:.2f} th")
        m5.metric("Lebar interval (P50−P10)", f"{width:.2f} th")

        st.caption(f"Std dev hasil Monte Carlo = {mc_result['std']:.2f} tahun.")

        st.markdown(
            f"""
            **Dalam presentasi, hasil ini saya baca seperti berikut:**
            - **Deterministik = {det_val:.2f} tahun** adalah nilai dari perhitungan satu titik (tab Deterministic),
              saya jadikan **acuan pembanding** terhadap hasil simulasi.
            - **P10 = {p10:.2f} tahun** saya gunakan sebagai skenario yang lebih **konservatif**.
            - **P50 = {p50:.2f} tahun** saya gunakan sebagai **nilai tengah** atau estimasi utama hasil simulasi.
            - **P90 = {p90:.2f} tahun** saya gunakan sebagai batas yang lebih **optimis**.
            - **Lebar interval (P50 − P10) = {width:.2f} tahun** saya gunakan untuk melihat seberapa jauh
              sisi konservatif menyimpang dari nilai tengah. Semakin lebar, semakin besar ketidakpastian
              pada sisi bawah (downside).
            """
        )

        st.markdown("**Distribusi hasil ERL Monte Carlo**")

        hist_series = mc_result["draw_df"]["ERL_draw"].dropna()
        hist_df = pd.DataFrame({"ERL_draw": hist_series})

        # area arsir P10 - P50
        band_df = pd.DataFrame({"x1": [p10], "x2": [p50]})

        # garis penanda: P10, P50, P90, dan Deterministik
        rule_rows = [
            {"x": p10, "label": f"P10 = {p10:.2f}", "color": "#d62728", "dash": "0"},
            {"x": p50, "label": f"P50 = {p50:.2f}", "color": "#2ca02c", "dash": "0"},
            {"x": p90, "label": f"P90 = {p90:.2f}", "color": "#1f77b4", "dash": "0"},
        ]
        if pd.notna(det_val):
            rule_rows.append({"x": float(det_val), "label": f"Deterministik = {det_val:.2f}",
                              "color": "#9467bd", "dash": "6,4"})
        q_df = pd.DataFrame(rule_rows)

        base = alt.Chart(hist_df)

        # 1) area arsir antara P10 dan P50
        shade = alt.Chart(band_df).mark_rect(opacity=0.18, color="#2ca02c").encode(
            x="x1:Q",
            x2="x2:Q",
        )

        # 2) histogram
        hist = base.mark_bar(opacity=0.65, color="#4c78a8").encode(
            x=alt.X("ERL_draw:Q", bin=alt.Bin(maxbins=25), title="ERL (tahun)"),
            y=alt.Y("count():Q", title="Jumlah simulasi"),
            tooltip=[alt.Tooltip("count():Q", title="Jumlah")],
        )

        # 3) garis penanda (P10/P50/P90 solid, deterministik putus-putus)
        rules = alt.Chart(q_df).mark_rule(strokeWidth=3).encode(
            x="x:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            strokeDash=alt.StrokeDash("dash:N", scale=None, legend=None),
            tooltip=["label:N"],
        )

        labels = alt.Chart(q_df).mark_text(
            align="left", dx=6, dy=-6, fontSize=12, fontWeight="bold", angle=270,
        ).encode(
            x="x:Q",
            y=alt.value(8),
            text="label:N",
            color=alt.Color("color:N", scale=None, legend=None),
        )

        chart = (shade + hist + rules + labels).properties(height=380)
        st.altair_chart(chart, use_container_width=True)

        st.caption(
            f"Histogram = sebaran {mc_cfg['n_draws']} simulasi Monte Carlo. "
            f"Garis merah = P10 ({p10:.2f}), hijau = P50 ({p50:.2f}), biru = P90 ({p90:.2f}); "
            f"garis ungu putus-putus = nilai deterministik ({det_val:.2f}). "
            f"Area hijau yang diarsir menandai rentang **P10–P50** dengan lebar **{width:.2f} tahun**."
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Ringkasan hasil**")
            st.dataframe(pd.DataFrame({
                "Metode": ["Deterministik", "Monte Carlo P10", "Monte Carlo P50", "Monte Carlo P90"],
                "ERL (tahun)": [
                    round(det_val, 4) if pd.notna(det_val) else np.nan,
                    round(p10, 4), round(p50, 4), round(p90, 4),
                ],
            }), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Contoh 100 hasil simulasi pertama**")
            with st.container(height=300, border=True):
                st.markdown(
                    "<div style='height:1.75rem'></div>", unsafe_allow_html=True
                )
                st.dataframe(
                    mc_result["draw_df"].head(100).round(4),
                    width="stretch",
                    height="stretch",
                    hide_index=True,
                )

        st.info(
            "Monte Carlo saya gunakan untuk menunjukkan bahwa umur sisa aset tidak sebaiknya dibaca sebagai "
            "satu angka pasti. Karena parameter Weibull, DF, dan CF masih punya variasi, hasil ERL saya tampilkan "
            "sebagai rentang **P10 – P50 – P90**, dengan nilai **deterministik** sebagai pembanding."
        )

st.caption(
    "Aplikasi ini adalah versi demo untuk presentasi sidang. Perhitungan riset lengkap tetap dilakukan di notebook "
    "dengan struktur lebih rinci sampai ke level sub-metrik mentah."
)
