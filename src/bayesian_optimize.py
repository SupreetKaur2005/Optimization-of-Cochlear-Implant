import numpy as np
import optuna
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from p2_processing import generate_electrodogram, build_mel_filterbank, CONFIG
import soundfile as sf
import librosa
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
P1_DIR  = Path(r"D:\MINORRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRR\Optimization-of-Cochlear-Implant\processed-p1\timit\train")
WAV_DIR = Path(r"D:\MINORRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRR\Optimization-of-Cochlear-Implant\TIMIT\TRAIN")
OUT_DIR = Path(r"D:\MINORRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRR\Optimization-of-Cochlear-Implant\results\p3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load matched files (same as sensitivity script) ────────────────────────
def load_matched_files():
    p1_files  = {f.stem: f for f in P1_DIR.glob("*.npz")}
    wav_files = {f.stem: f for f in WAV_DIR.rglob("*.WAV")}
    
    # Build reverse lookup: sentence_id -> full_p1_key
    sentence_to_p1key = {}
    for full_key in p1_files.keys():
        sentence_id = full_key.split("_")[-1]  # e.g. SA1
        sentence_to_p1key[sentence_id] = full_key
    
    # Also try two-segment suffix as fallback
    sentence2_to_p1key = {}
    for full_key in p1_files.keys():
        parts = full_key.split("_")
        if len(parts) >= 2:
            two_seg = "_".join(parts[-2:])  # e.g. FCJF0_SA1
            sentence2_to_p1key[two_seg] = full_key
    
    matched = []
    for wav_stem, wav_path in wav_files.items():
        if wav_stem in sentence_to_p1key:
            p1_stem = sentence_to_p1key[wav_stem]
            matched.append((p1_files[p1_stem], wav_path))
        elif wav_stem in sentence2_to_p1key:
            p1_stem = sentence2_to_p1key[wav_stem]
            matched.append((p1_files[p1_stem], wav_path))
    
    return matched

matched = load_matched_files()[:120]
print(f"  Using {len(matched)} matched file pairs")

# ── Scoring function ───────────────────────────────────────────────────────
def score_config(cfg: dict) -> float:
    """
    Returns mean Pearson correlation between
    P2 electrodogram rows and P1 mel rows.
    Higher = CI output closer to normal hearing.
    """
    scores = []
    sos_list, _ = build_mel_filterbank(
        cfg["n_channels"], cfg["fmin"], cfg["fmax"],
        cfg["sr"], cfg["filter_order"]
    )

    for p1_path, wav_path in matched:
        p1_data = np.load(p1_path)
        p1_feat = p1_data['log_mel']            # (80, T_p1)
        y, sr   = sf.read(wav_path)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != cfg["sr"]:
            y = librosa.resample(y, orig_sr=sr, target_sr=cfg["sr"])

        elec = generate_electrodogram(y, cfg)  # (C, T2)

        # Align time axes
        T = min(p1_feat.shape[1], elec.shape[1])
        p1_trim   = p1_feat[:, :T]
        elec_trim = elec[:, :T]

        # Correlation: compare each channel row vs averaged P1 rows
        p1_mean = p1_trim.mean(axis=0)        # (T,)
        for ch in range(elec_trim.shape[0]):
            r = np.corrcoef(elec_trim[ch], p1_mean)[0, 1]
            if not np.isnan(r):
                scores.append(r)

    return float(np.mean(scores)) if scores else 0.0

# ── Optuna Objective ───────────────────────────────────────────────────────
def objective(trial):
    cfg = dict(CONFIG)   # start from defaults

    # Only tune top-3 important parameters
    cfg["gamma"]     = trial.suggest_float("gamma",      0.40, 0.85)
    cfg["n_channels"]= trial.suggest_int  ("n_channels", 14,   22  )
    cfg["fmin"]      = trial.suggest_float("fmin",       100,  500 )

    # Fix low-importance params at defaults
    # cfg["fmax"], cfg["pre_emph_alpha"], etc. stay as CONFIG values

    return score_config(cfg)

# ── Run Optimization ───────────────────────────────────────────────────────
if __name__ == "__main__":
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="CI_parameter_optimization"
    )

    print("\nRunning Bayesian Optimization (100 trials)...")
    print("This will take ~10-15 minutes\n")

    study.optimize(objective, n_trials=100, show_progress_bar=True)

    # ── Results ────────────────────────────────────────────────────────────
    best = study.best_trial
    print("\n" + "="*55)
    print("  OPTIMIZATION COMPLETE")
    print("="*55)
    print(f"  Baseline score  : 0.04822")
    print(f"  Best score      : {best.value:.5f}")
    print(f"  Improvement     : {((best.value/0.04822)-1)*100:.1f}%")
    print("\n  Best parameters found:")
    for k, v in best.params.items():
        default = CONFIG.get(k, "N/A")
        print(f"    {k:20s}: {default} → {v:.4f}")

    # Save results
    np.save(OUT_DIR / "bayesian_best_params.npy", best.params)

    # Plot optimization history
    try:
        import matplotlib.pyplot as plt
        import optuna.visualization.matplotlib as optuna_plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Trial scores over time
        scores = [t.value for t in study.trials]
        axes[0].plot(scores, alpha=0.4, color='steelblue', label='trial score')
        axes[0].plot(np.maximum.accumulate(scores), color='red', lw=2, label='best so far')
        axes[0].axhline(0.04822, color='gray', linestyle='--', label='baseline')
        axes[0].set_xlabel("Trial"); axes[0].set_ylabel("Score")
        axes[0].set_title("Bayesian Optimization Progress")
        axes[0].legend()

        # Parameter importance
        importances = optuna.importance.get_param_importances(study)
        axes[1].barh(list(importances.keys()), list(importances.values()), color='steelblue')
        axes[1].set_title("Parameter Importance (from Optuna)")
        axes[1].set_xlabel("Importance Score")

        plt.tight_layout()
        plt.savefig(OUT_DIR / "bayesian_optimization_results.png", dpi=150)
        print(f"\n  Plot saved → {OUT_DIR / 'bayesian_optimization_results.png'}")
    except Exception as e:
        print(f"  Plot skipped: {e}")

    print("\n[DONE] Next step: run pipeline with best params and compare vs baseline")