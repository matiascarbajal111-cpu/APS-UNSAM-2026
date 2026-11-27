import numpy as np
import matplotlib.pyplot as plt

# Espectro original en frecuencia normalizada w in [-pi, pi] (donde pi = fs_orig / 2)
def espectro_original(w):
    w_wrap = (w + np.pi) % (2 * np.pi) - np.pi
    mag = np.zeros_like(w_wrap)
    # Espectro extendido hasta 0.85*pi para visualizar qué parte se recorta y qué parte se estira
    mask_pos = (w_wrap >= 0) & (w_wrap <= 0.85 * np.pi)
    mask_neg = (w_wrap < 0) & (w_wrap >= -0.85 * np.pi)
    mag[mask_pos] = 1.0 - (w_wrap[mask_pos] / (0.85 * np.pi))
    mag[mask_neg] = 1.0 + (w_wrap[mask_neg] / (0.85 * np.pi))
    return mag

D_vals = [1, 2, 3, 4, 5, 6, 7]
w_orig = np.linspace(0, np.pi, 2000)  # Eje original [0, pi] (1.0 = fs_orig / 2)
w_out = np.linspace(0, np.pi, 2000)   # Eje de salida [0, pi]  (1.0 = fs_nueva / 2 = fs_orig / 2D)

fig, axes = plt.subplots(len(D_vals), 2, figsize=(13, 11.5), sharex=True)

for idx, D in enumerate(D_vals):
    # =========================================================================
    # COLUMNA IZQUIERDA: Vista en el espectro ORIGINAL (cómo baja la nueva Nyquist)
    # =========================================================================
    ax_izq = axes[idx, 0]
    X_orig = espectro_original(w_orig)
    limite_nyq_nueva = 1.0 / D  # Nueva Nyquist en fracción de la Nyquist original (pi / D)

    # Espectro completo original (en gris lo que debe matar el filtro antialiasing)
    ax_izq.plot(w_orig / np.pi, X_orig, color='gray', linestyle='--', linewidth=1.2,
                label='Rechazado por antialiasing (> $f_s/(2D)$)' if idx == 1 else "")

    # Banda que sobrevive [0, pi/D]
    mask_keep = (w_orig <= np.pi / D)
    ax_izq.fill_between(w_orig[mask_keep] / np.pi, 0, X_orig[mask_keep], color='tab:blue', alpha=0.35)
    ax_izq.plot(w_orig[mask_keep] / np.pi, X_orig[mask_keep], color='tab:blue', linewidth=2.2,
                label='Banda útil conservada' if idx == 0 else "")

    # Marcador de la nueva Nyquist: fs' / 2 = fs / (2D)
    ax_izq.axvline(limite_nyq_nueva, color='red', linestyle=':', linewidth=1.8,
                   label='Nueva Nyquist ($f_s\'/2 = f_s/(2D)$)' if idx == 0 else "")
    ax_izq.text(min(limite_nyq_nueva + 0.015, 0.72), 0.82,
                f"$f_N' = \\frac{{f_s}}{{{2*D}}}$ ($\\pi/{D}$)",
                color='red', fontsize=8.5, fontweight='bold')

    ax_izq.set_ylabel(f'$D = {D}$', fontweight='bold', rotation=0, labelpad=25, va='center')
    ax_izq.set_ylim(-0.05, 1.2)
    ax_izq.set_yticks([0, 1])
    ax_izq.grid(True, linestyle=':', alpha=0.5)
    if idx in [0, 1]:
        ax_izq.legend(loc='upper right', fontsize=8)

    # =========================================================================
    # COLUMNA DERECHA: Vista en el espectro DIEZMADO (estiramiento a [0, pi])
    # =========================================================================
    ax_der = axes[idx, 1]
    # Tras filtrar con antialiasing ideal en pi/D y diezmar por D: X_dec(e^{jw'}) = (1/D) * X(e^{j*w'/D})
    # (Se normaliza amplitud visualmente para comparar forma espectral)
    X_dec = espectro_original(w_out / D)

    ax_der.fill_between(w_out / np.pi, 0, X_dec, color='tab:green', alpha=0.35)
    ax_der.plot(w_out / np.pi, X_dec, color='tab:green', linewidth=2.2,
                label='Espectro estirado en nueva banda $[0, \\pi]$' if idx == 0 else "")
    ax_der.axvline(1.0, color='red', linestyle=':', linewidth=1.8)

    ax_der.set_ylim(-0.05, 1.2)
    ax_der.set_yticks([0, 1])
    ax_der.grid(True, linestyle=':', alpha=0.5)
    if idx == 0:
        ax_der.legend(loc='upper right', fontsize=8)

axes[0, 0].set_title('1) Espectro Original: retroceso de Nyquist ($f_N\' = f_s / 2D$)', fontsize=11, fontweight='bold')
axes[0, 1].set_title('2) Espectro Diezmado: estiramiento a todo $[0, \\pi]$', fontsize=11, fontweight='bold')

axes[-1, 0].set_xlabel(r'Frecuencia original $\omega / \pi$ ($1.0 = f_s/2$)', fontsize=10)
axes[-1, 1].set_xlabel(r"Frecuencia de salida $\omega' / \pi$ ($1.0 = f_s'/2 = f_s/(2D)$)", fontsize=10)

plt.tight_layout()
plt.show()