#%% ============================================================
# IMPORTACIONES
# ============================================================

import numpy as np
import scipy.io as sio
import scipy.signal as signal
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


#%% ============================================================
# 1. LECTURA DE LA SEÑAL ECG
# ============================================================

fs_ecg = 1000.0  # Frecuencia de muestreo [Hz]

# Cargar archivo .mat
mat_struct = sio.loadmat('./ECG_TP4.mat')

# Extraer señal ECG
ecg_one_lead = mat_struct['ecg_lead'].flatten().astype(float)

# Patrones de latidos
hb_1 = mat_struct['heartbeat_pattern1']
hb_2 = mat_struct['heartbeat_pattern2']

# Cantidad de muestras y vector temporal
N = len(ecg_one_lead)
t_ecg = np.arange(N) / fs_ecg
cant_muestras = ecg_one_lead.shape[0]


#%% ============================================================
# 2. DISEÑO DE FILTROS IIR
# ============================================================

ws1 = 0.1      # [Hz] Frecuencia límite de banda de rechazo inferior
wp1 = 1.0      # [Hz] Frecuencia límite de banda pasante inferior
wp2 = 35.0     # [Hz] Frecuencia límite de banda pasante superior
ws2 = 50.0     # [Hz] Frecuencia límite de banda de rechazo superior

wp = [wp1, wp2]
ws = [ws1, ws2]

Gpass = 3      # [dB] Atenuación máxima en banda pasante
Gstop = 40     # [dB] Atenuación mínima en banda de rechazo

ripple = Gpass
att = Gstop

# Diseño de los tres filtros
sos_butt = signal.iirdesign(
    wp, ws, Gpass, Gstop,
    ftype='butter', fs=fs_ecg, output='sos'
)

sos_cheby2 = signal.iirdesign(
    wp, ws, Gpass, Gstop,
    ftype='cheby2', fs=fs_ecg, output='sos'
)

sos_cauer = signal.iirdesign(
    wp, ws, Gpass, Gstop,
    ftype='cauer', fs=fs_ecg, output='sos'
)

y_min, y_max = -100, 5


#%% ============================================================
# 3. RESPUESTAS EN FRECUENCIA DE LOS FILTROS IIR
# ============================================================

def calc_resp(sos, leg_str, fig_n_axes):

    # Respuesta en frecuencia
    f, h = signal.freqz_sos(sos, worN=8192, fs=fs_ecg)

    # Módulo en dB
    modulo_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))

    # Fase
    fase_rad = np.unwrap(np.angle(h))

    # Retardo de grupo
    omega = 2 * np.pi * f
    retardo_s = -np.gradient(fase_rad, omega)

    # Evitar graficar retardos donde el filtro rechaza
    # prácticamente toda la señal
    umbral_db = -80
    valido = modulo_db > umbral_db
    retardo_s_plot = np.where(valido, retardo_s, np.nan)

    (fig, (ax_mod, ax_fase)) = fig_n_axes

    # Módulo
    ax_mod.plot(f, modulo_db, linewidth=1.5, label=leg_str)
    ax_mod.set_ylim(y_min, y_max)
    ax_mod.set_ylabel("Módulo (dB)")
    ax_mod.set_title("Respuesta en frecuencia y plantilla")
    ax_mod.grid(True)

    # Fase
    ax_fase.plot(f, fase_rad, label=leg_str, linewidth=1.2)
    ax_fase.axvline(ws1, color="gray", linestyle=":")
    ax_fase.axvline(wp1, color="gray", linestyle=":")
    ax_fase.axvline(wp2, color="gray", linestyle=":")
    ax_fase.axvline(ws2, color="gray", linestyle=":")
    ax_fase.set_xlabel("Frecuencia (Hz)")
    ax_fase.set_ylabel("Fase (rad)")
    ax_fase.grid(True)

    # Retardo de grupo
    plt.figure(2, figsize=(10, 4))
    plt.plot(f, retardo_s_plot, label=leg_str)
    plt.axvline(wp1, color="orange", linestyle="--", label=f"wp1 = {wp1} Hz")
    plt.axvline(wp2, color="orange", linestyle="--", label=f"wp2 = {wp2} Hz")
    plt.axvline(ws1, color="red", linestyle="--", label=f"ws1 = {ws1} Hz")
    plt.axvline(ws2, color="red", linestyle="--", label=f"ws2 = {ws2} Hz")
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("Retardo de grupo (s)")
    plt.title("Retardo de grupo del filtro IIR")
    plt.grid(True)
    plt.legend()


# Graficar respuestas
plt.close('all')

fig_n_axes = plt.subplots(
    2, 1, sharex=True, num=1,
    figsize=(10, 7), constrained_layout=True
)

calc_resp(sos_butt, 'butter', fig_n_axes)
calc_resp(sos_cheby2, 'cheby2', fig_n_axes)
calc_resp(sos_cauer, 'cauer', fig_n_axes)


#%% ============================================================
# 4. PLANTILLA DE LOS FILTROS IIR
# ============================================================

(fig, (ax_mod, ax_fase)) = fig_n_axes

# Banda de rechazo inferior
rect_rechazo1 = Rectangle(
    (0, -att), ws1, y_max + att,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2, label='Plantilla'
)
ax_mod.add_patch(rect_rechazo1)

# Banda pasante
rect_pasante = Rectangle(
    (wp1, y_min), wp2 - wp1, -ripple - y_min,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2
)
ax_mod.add_patch(rect_pasante)

# Banda de rechazo superior
rect_rechazo2 = Rectangle(
    (ws2, -att), fs_ecg / 2 - ws2, y_max + att,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2
)
ax_mod.add_patch(rect_rechazo2)

# Límites de frecuencia
ax_mod.axvline(ws1, color="gray", linestyle=":")
ax_mod.axvline(wp1, color="gray", linestyle=":")
ax_mod.axvline(wp2, color="gray", linestyle=":")
ax_mod.axvline(ws2, color="gray", linestyle=":")

# Etiquetas
ax_mod.text(
    (wp1 + wp2) / 2, y_max - 6,
    "Banda pasante\npermitida: 0 a -3 dB",
    ha="center", va="top", fontsize=9
)

ax_mod.text(
    (ws2 + fs_ecg / 2) / 2, y_max - 6,
    "Banda de rechazo\npermitida: <= -40 dB",
    ha="center", va="top", fontsize=9
)

ax_mod.text(
    (wp2 + ws2) / 2, y_min + 5,
    "Transición",
    ha="center", va="bottom", fontsize=9
)

ax_mod.legend(loc="lower left", fontsize=8)


#%% ============================================================
# 5. RESPUESTA AL IMPULSO DE LOS FILTROS IIR
# ============================================================

delta_k = signal.unit_impulse(1000)

resp_imp_butt = signal.sosfiltfilt(sos_butt, delta_k)
resp_imp_cheby2 = signal.sosfiltfilt(sos_cheby2, delta_k)
resp_imp_cauer = signal.sosfiltfilt(sos_cauer, delta_k)

# Graficar respuestas al impulso
plt.figure(3)

plt.plot(resp_imp_butt, linewidth=1.25, label='butter')
plt.plot(resp_imp_cheby2, linewidth=1.25, label='cheby2')
plt.plot(resp_imp_cauer, linewidth=1.25, label='cauer')
plt.legend()
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.title("Respuesta al impulso")
plt.grid(True)

plt.figure(4)
plt.plot(resp_imp_butt, linewidth=1.25, label='butter')
plt.legend()
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.title("Respuesta al impulso")
plt.grid(True)

plt.figure(5)
plt.plot(resp_imp_cheby2, linewidth=1.25, label='cheby2', color='orange')
plt.legend()
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.title("Respuesta al impulso")
plt.grid(True)


#%% ============================================================
# 6. FILTRADO DE LA SEÑAL ECG CON FILTROS IIR
# ============================================================

ECG_f_butt = signal.sosfiltfilt(sos_butt, ecg_one_lead)
ECG_f_cheby2 = signal.sosfiltfilt(sos_cheby2, ecg_one_lead)
ECG_f_cauer = signal.sosfiltfilt(sos_cauer, ecg_one_lead)


#%% Regiones de interés con ruido

regs_interes = (
    [4000, 5500],
    [10e3, 11e3],
)

for ii in regs_interes:

    inicio = int(max(0, ii[0]))
    fin = int(min(cant_muestras, ii[1]))

    zoom_region = np.arange(inicio, fin)

    plt.figure(figsize=(12, 5))

    plt.plot(zoom_region, ecg_one_lead[inicio:fin],
             label='ECG original', linewidth=1.5)

    plt.plot(zoom_region, ECG_f_butt[inicio:fin],
             label='Butterworth')

    plt.plot(zoom_region, ECG_f_cheby2[inicio:fin],
             label='Chebyshev II')

    plt.plot(zoom_region, ECG_f_cauer[inicio:fin],
             label='Cauer')

    plt.title('ECG filtering example from ' +
              str(inicio) + ' to ' + str(fin))

    plt.ylabel('Adimensional')
    plt.xlabel('Muestras (#)')

    axes_hdl = plt.gca()
    axes_hdl.legend()
    axes_hdl.set_yticks(())

    plt.show()


#%% Regiones de interés sin ruido

regs_interes = (
    np.array([5, 5.2]) * 60 * fs_ecg,
    np.array([12, 12.4]) * 60 * fs_ecg,
    np.array([15, 15.2]) * 60 * fs_ecg,
)

for ii in regs_interes:

    inicio = int(max(0, ii[0]))
    fin = int(min(cant_muestras, ii[1]))

    zoom_region = np.arange(inicio, fin)

    plt.figure(figsize=(12, 5))

    plt.plot(zoom_region, ecg_one_lead[inicio:fin],
             label='ECG original', linewidth=1.5)

    plt.plot(zoom_region, ECG_f_butt[inicio:fin],
             label='Butterworth')

    plt.plot(zoom_region, ECG_f_cheby2[inicio:fin],
             label='Chebyshev II')

    plt.plot(zoom_region, ECG_f_cauer[inicio:fin],
             label='Cauer')

    plt.title('ECG filtering example from ' +
              str(inicio) + ' to ' + str(fin))

    plt.ylabel('Adimensional')
    plt.xlabel('Muestras (#)')

    axes_hdl = plt.gca()
    axes_hdl.legend()
    axes_hdl.set_yticks(())

    plt.show()


#%% ============================================================
# 7. DISEÑO DE FILTROS FIR POR VENTANAS (firwin2)
# ============================================================

# Cantidad de coeficientes (impar -> Tipo I, fase lineal exacta)
# Se usa un orden alto para resolver la transición estrecha de 0.1 Hz a 1.0 Hz
taps_win = 3000

# Vectores de frecuencia y ganancia para el pasabanda del ECG
frec_fir = [0.0, ws1, wp1, wp2, ws2, fs_ecg / 2]
gain_fir = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]

# Diseño con las tres ventanas
b_win_boxcar = signal.firwin2(
    taps_win, frec_fir, gain_fir,
    window='boxcar', fs=fs_ecg
)

b_win_hamming = signal.firwin2(
    taps_win, frec_fir, gain_fir,
    window='hamming', fs=fs_ecg
)

b_win_blackman = signal.firwin2(
    taps_win, frec_fir, gain_fir,
    window='blackman', fs=fs_ecg
)


#%% ============================================================
# 8. RESPUESTAS EN FRECUENCIA DE LOS FILTROS FIR
# ============================================================

def calc_resp_fir(b, leg_str, fig_n_axes):

    # Respuesta en frecuencia (denominador a = [1.0] para FIR)
    f, h = signal.freqz(b, [1.0], worN=8192, fs=fs_ecg)

    # Módulo en dB y fase desenrollada
    modulo_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    fase_rad = np.unwrap(np.angle(h))

    # Retardo de grupo
    omega = 2 * np.pi * f
    retardo_s = -np.gradient(fase_rad, omega)

    umbral_db = -80
    valido = modulo_db > umbral_db
    retardo_s_plot = np.where(valido, retardo_s, np.nan)

    (fig, (ax_mod, ax_fase)) = fig_n_axes

    # Módulo
    ax_mod.plot(f, modulo_db, linewidth=1.5, label=leg_str)
    ax_mod.set_ylim(y_min, y_max)
    ax_mod.set_ylabel("Módulo (dB)")
    ax_mod.set_title("Respuesta en frecuencia FIR (Ventanas) y plantilla")
    ax_mod.grid(True)

    # Fase
    ax_fase.plot(f, fase_rad, label=leg_str, linewidth=1.2)
    ax_fase.axvline(ws1, color="gray", linestyle=":")
    ax_fase.axvline(wp1, color="gray", linestyle=":")
    ax_fase.axvline(wp2, color="gray", linestyle=":")
    ax_fase.axvline(ws2, color="gray", linestyle=":")
    ax_fase.set_xlabel("Frecuencia (Hz)")
    ax_fase.set_ylabel("Fase (rad)")
    ax_fase.grid(True)

    # Retardo de grupo
    plt.figure(10, figsize=(10, 4))
    plt.plot(f, retardo_s_plot, label=leg_str)
    plt.axvline(wp1, color="orange", linestyle="--")
    plt.axvline(wp2, color="orange", linestyle="--")
    plt.axvline(ws1, color="red", linestyle="--")
    plt.axvline(ws2, color="red", linestyle="--")
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("Retardo de grupo (s)")
    plt.title("Retardo de grupo del filtro FIR (Ventanas)")
    plt.grid(True)
    plt.legend()


# Graficar respuestas
fig_fir_axes = plt.subplots(
    2, 1, sharex=True, num=9,
    figsize=(10, 7), constrained_layout=True
)

calc_resp_fir(b_win_boxcar, 'Boxcar', fig_fir_axes)
calc_resp_fir(b_win_hamming, 'Hamming', fig_fir_axes)
calc_resp_fir(b_win_blackman, 'Blackman', fig_fir_axes)


#%% ============================================================
# 9. PLANTILLA DE LOS FILTROS FIR
# ============================================================

(fig_fir, (ax_mod_fir, ax_fase_fir)) = fig_fir_axes

# Banda de rechazo inferior
ax_mod_fir.add_patch(Rectangle(
    (0, -att), ws1, y_max + att,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2, label='Plantilla'
))

# Banda pasante
ax_mod_fir.add_patch(Rectangle(
    (wp1, y_min), wp2 - wp1, -ripple - y_min,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2
))

# Banda de rechazo superior
ax_mod_fir.add_patch(Rectangle(
    (ws2, -att), fs_ecg / 2 - ws2, y_max + att,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2
))

ax_mod_fir.axvline(ws1, color="gray", linestyle=":")
ax_mod_fir.axvline(wp1, color="gray", linestyle=":")
ax_mod_fir.axvline(wp2, color="gray", linestyle=":")
ax_mod_fir.axvline(ws2, color="gray", linestyle=":")

ax_mod_fir.legend(loc="lower left", fontsize=8)


#%% ============================================================
# 10. RESPUESTA AL IMPULSO DE LOS FILTROS FIR
# ============================================================

plt.figure(11, figsize=(10, 4))

plt.plot(b_win_boxcar, linewidth=1.2, label='Boxcar')
plt.plot(b_win_hamming, linewidth=1.2, label='Hamming')
plt.plot(b_win_blackman, linewidth=1.2, label='Blackman')

plt.legend()
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.title("Respuesta al impulso causal h[n] (Ventanas)")
plt.grid(True)


#%% ============================================================
# 11. FILTRADO DEL ECG CON FILTROS FIR
# ============================================================

ECG_fir_boxcar = signal.filtfilt(b_win_boxcar, [1.0], ecg_one_lead)
ECG_fir_hamming = signal.filtfilt(b_win_hamming, [1.0], ecg_one_lead)
ECG_fir_blackman = signal.filtfilt(b_win_blackman, [1.0], ecg_one_lead)


#%% Regiones de interés con ruido

regs_interes = (
    [4000, 5500],
    [10e3, 11e3],
)

for ii in regs_interes:

    inicio = int(max(0, ii[0]))
    fin = int(min(cant_muestras, ii[1]))

    zoom_region = np.arange(inicio, fin)

    plt.figure(figsize=(12, 5))

    plt.plot(zoom_region, ecg_one_lead[inicio:fin],
             label='ECG original', linewidth=1.5)

    plt.plot(zoom_region, ECG_fir_boxcar[inicio:fin],
             label='FIR Boxcar')

    plt.plot(zoom_region, ECG_fir_hamming[inicio:fin],
             label='FIR Hamming')

    plt.plot(zoom_region, ECG_fir_blackman[inicio:fin],
             label='FIR Blackman')

    plt.title(f'Filtrado FIR (Ventanas) del ECG de {inicio} a {fin}')
    plt.ylabel('Adimensional')
    plt.xlabel('Muestras (#)')
    plt.legend()
    plt.gca().set_yticks(())

    plt.show()


#%% ============================================================
# DISEÑO DE FILTRO FIR POR CUADRADOS MÍNIMOS (firls)
# ============================================================

# Cantidad de coeficientes (impar -> Tipo I, fase lineal exacta)[cite: 10]
taps_ls = 1001

# Definición de bandas en pares [inicio, fin] de cada banda útil
# Las zonas intermedias [ws1, wp1] y [wp2, ws2] quedan libres ("no me importa")
bands_ls   = [0.0, ws1, wp1, wp2, ws2, fs_ecg / 2]
desired_ls = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]

# Pesos por banda (3 elementos): [rechazo_inf, pasante, rechazo_sup]
# Mayor peso en bandas de rechazo para forzar atenuación <= -40 dB
pesos_ls   = [10, 1, 10]

b_fir_ls = signal.firls(
    numtaps=taps_ls,
    bands=bands_ls,
    desired=desired_ls,
    weight=pesos_ls,
    fs=fs_ecg
)


#%% ============================================================
# RESPUESTA EN FRECUENCIA Y PLANTILLA (firls)
# ============================================================

# Usamos una grilla densa logarítmica para ver con claridad la zona de 0.1 a 1 Hz
f_grid = np.logspace(-2, np.log10(fs_ecg / 2), 8192)
f_ls, h_ls = signal.freqz(b_fir_ls, [1.0], worN=f_grid, fs=fs_ecg)

modulo_db_ls = 20 * np.log10(np.maximum(np.abs(h_ls), 1e-12))
fase_rad_ls  = np.unwrap(np.angle(h_ls))

fig_ls, (ax_mod_ls, ax_fase_ls) = plt.subplots(
    2, 1, sharex=True, num=12,
    figsize=(10, 7), constrained_layout=True
)

# --- Módulo ---
ax_mod_ls.plot(f_ls, modulo_db_ls, linewidth=1.5, color='tab:blue', label=f'FIR LS (pesos={pesos_ls})')
ax_mod_ls.set_xscale('log')  # Escala logarítmica para inspeccionar bien 0.1 Hz - 1 Hz[cite: 6]
ax_mod_ls.set_xlim(0.02, fs_ecg / 2)
ax_mod_ls.set_ylim(y_min, y_max)
ax_mod_ls.set_ylabel("Módulo (dB)")
ax_mod_ls.set_title("Respuesta en frecuencia FIR Least-Squares (firls) y plantilla")
ax_mod_ls.grid(True, which='both', linestyle=':', alpha=0.7)

# Plantilla sobre el gráfico de módulo
ax_mod_ls.add_patch(Rectangle((0.02, -att), ws1 - 0.02, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2, label='Plantilla'))
ax_mod_ls.add_patch(Rectangle((wp1, y_min), wp2 - wp1, -ripple - y_min, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))
ax_mod_ls.add_patch(Rectangle((ws2, -att), fs_ecg / 2 - ws2, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))

ax_mod_ls.axvline(ws1, color="gray", linestyle=":")
ax_mod_ls.axvline(wp1, color="gray", linestyle=":")
ax_mod_ls.axvline(wp2, color="gray", linestyle=":")
ax_mod_ls.axvline(ws2, color="gray", linestyle=":")
ax_mod_ls.legend(loc="lower left", fontsize=8)

# --- Fase ---
ax_fase_ls.plot(f_ls, fase_rad_ls, linewidth=1.2, color='tab:blue', label='Fase FIR LS')
ax_fase_ls.axvline(ws1, color="gray", linestyle=":")
ax_fase_ls.axvline(wp1, color="gray", linestyle=":")
ax_fase_ls.axvline(wp2, color="gray", linestyle=":")
ax_fase_ls.axvline(ws2, color="gray", linestyle=":")
ax_fase_ls.set_xlabel("Frecuencia (Hz) [escala log]")
ax_fase_ls.set_ylabel("Fase (rad)")
ax_fase_ls.grid(True, which='both', linestyle=':', alpha=0.7)
ax_fase_ls.legend(loc="lower left", fontsize=8)

plt.show()


#%% ============================================================
# RESPUESTA AL IMPULSO Y FILTRADO DEL ECG CON firls
# ============================================================

plt.figure(13, figsize=(10, 4))
plt.plot(b_fir_ls, linewidth=1.2, color='tab:blue', label='FIR LS h[n]')
plt.title("Respuesta al impulso causal h[n] - FIR Least-Squares")
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.grid(True)
plt.legend()
plt.show()

# Filtrado de fase cero (filtfilt) sobre el ECG[cite: 6]
ECG_fir_ls = signal.filtfilt(b_fir_ls, [1.0], ecg_one_lead)

# Regiones de interés con ruido
regs_interes = (
    [4000, 5500],
    [10e3, 11e3],
)

for ii in regs_interes:
    inicio = int(max(0, ii[0]))
    fin = int(min(cant_muestras, ii[1]))
    zoom_region = np.arange(inicio, fin)

    plt.figure(figsize=(12, 5))
    plt.plot(zoom_region, ecg_one_lead[inicio:fin], label='ECG original', linewidth=1.5)
    plt.plot(zoom_region, ECG_fir_ls[inicio:fin],   label='FIR LS (filtfilt)', linewidth=1.2)
    plt.title(f'Filtrado FIR LS del ECG de {inicio} a {fin}')
    plt.ylabel('Adimensional')
    plt.xlabel('Muestras (#)')
    plt.legend()
    plt.gca().set_yticks(())
    plt.show()
#%% ============================================================
# FIN DEL PROGRAMA
# ============================================================
