# %%
#IMPORTACIONES 
import numpy as np
import scipy.io as sio
import scipy.signal as signal              
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# %%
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
# ============================================================


# %%
#%%................... Diseño de filtro ...................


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
# ============================================================


# %%
#%% Función para calcular y graficar las respuestas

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
# ============================================================


# %%
#%% Graficar las respuestas de los filtros

#%% Graficar las respuestas de los filtros

plt.close('all')

fig_n_axes = plt.subplots(
    2, 1, sharex=True, num=1,
    figsize=(10, 7), constrained_layout=True
)

calc_resp(sos_butt, 'butter', fig_n_axes)
calc_resp(sos_cheby2, 'cheby2', fig_n_axes)
calc_resp(sos_cauer, 'cauer', fig_n_axes)


#%% Graficar la plantilla del filtro

(fig, (ax_mod, ax_fase)) = fig_n_axes

# Banda de rechazo inferior (0 a ws1)
rect_rechazo1 = Rectangle(
    (0, -att), ws1, y_max + att,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2, label='Plantilla'
)
ax_mod.add_patch(rect_rechazo1)

# Banda pasante (wp1 a wp2)
rect_pasante = Rectangle(
    (wp1, y_min), wp2 - wp1, -ripple - y_min,
    facecolor="red", alpha=0.12,
    edgecolor="red", hatch="xxx",
    linewidth=1.2
)
ax_mod.add_patch(rect_pasante)

# Banda de rechazo superior (ws2 a fs/2)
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


# %%
#%% Calcular la respuesta al impulso

delta_k = signal.unit_impulse(1000)

resp_imp_butt = signal.sosfilt(sos_butt, delta_k)
resp_imp_cheby2 = signal.sosfilt(sos_cheby2, delta_k)
resp_imp_cauer = signal.sosfilt(sos_cauer, delta_k)


# %%
#%% Graficar respuesta al impulso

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
plt.plot(resp_imp_cheby2, linewidth=1.25, label='cheby2',color= 'orange')

plt.legend()
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.title("Respuesta al impulso")
plt.grid(True)

plt.show()


# %%
#%% Filtrado de la señal ECG

ECG_f_butt = signal.sosfilt(sos_butt, ecg_one_lead)
ECG_f_cheby2 = signal.sosfilt(sos_cheby2, ecg_one_lead)
ECG_f_cauer = signal.sosfilt(sos_cauer, ecg_one_lead)


# %%
#%% Regiones de interés con ruido

cant_muestras = ecg_one_lead.shape[0]

regs_interes = (
    [4000, 5500],       # muestras
    [10e3, 11e3],       # muestras
)

for ii in regs_interes:

    # Intervalo limitado de 0 a cant_muestras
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


# %%
#%% Regiones de interés sin ruido

regs_interes = (
    np.array([5, 5.2]) * 60 * fs_ecg,   # minutos a muestras
    np.array([12, 12.4]) * 60 * fs_ecg,
    np.array([15, 15.2]) * 60 * fs_ecg,
)

for ii in regs_interes:

    # Intervalo limitado de 0 a cant_muestras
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


# %%
Gpass_predist = Gpass / 2.0  # 1.5 dB
Gstop_predist = Gstop / 2.0  # 20.0 dB


# %%
#%% ============================================================
# 2. DISEÑO DE FILTROS FIR POR VENTANAS (firwin2)
# ============================================================

# Cantidad de coeficientes (impar -> Tipo I, fase lineal exacta)[cite: 1, 14]
# Se usa un orden alto para resolver la transición estrecha de 0.1 Hz a 1.0 Hz
taps_win = 3000  

# Vectores de frecuencia y ganancia para el pasabanda del ECG
frec_fir = [0.0, ws1, wp1, wp2, ws2, fs_ecg / 2]
gain_fir = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]

# Diseño con las tres ventanas
b_win_boxcar   = signal.firwin2(taps_win, frec_fir, gain_fir, window='boxcar',   fs=fs_ecg)
b_win_hamming  = signal.firwin2(taps_win, frec_fir, gain_fir, window='hamming',  fs=fs_ecg)
b_win_blackman = signal.firwin2(taps_win, frec_fir, gain_fir, window='blackman', fs=fs_ecg)


# %%
#%% ============================================================
# 3. FUNCIÓN PARA GRAFICAR RESPUESTA EN FRECUENCIA (VENTANAS)
# ============================================================

def calc_resp_fir(b, leg_str, fig_n_axes):
    # Respuesta en frecuencia (denominador a = [1.0] para FIR)
    f, h = signal.freqz(b, [1.0], worN=8192, fs=fs_ecg)

    # Módulo en dB y fase desenrollada
    modulo_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    fase_rad  = np.unwrap(np.angle(h))

    # Retardo de grupo (constante = (taps_win - 1) / (2 * fs_ecg))[cite: 2, 14]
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


#%% Graficar respuestas + Plantilla
fig_fir_axes = plt.subplots(
    2, 1, sharex=True, num=9,
    figsize=(10, 7), constrained_layout=True
)

calc_resp_fir(b_win_boxcar,   'Boxcar',   fig_fir_axes)
calc_resp_fir(b_win_hamming,  'Hamming',  fig_fir_axes)
calc_resp_fir(b_win_blackman, 'Blackman', fig_fir_axes)

(fig_fir, (ax_mod_fir, ax_fase_fir)) = fig_fir_axes

# Plantilla sobre el gráfico de módulo
ax_mod_fir.add_patch(Rectangle((0, -att), ws1, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2, label='Plantilla'))
ax_mod_fir.add_patch(Rectangle((wp1, y_min), wp2 - wp1, -ripple - y_min, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))
ax_mod_fir.add_patch(Rectangle((ws2, -att), fs_ecg / 2 - ws2, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))

ax_mod_fir.axvline(ws1, color="gray", linestyle=":")
ax_mod_fir.axvline(wp1, color="gray", linestyle=":")
ax_mod_fir.axvline(wp2, color="gray", linestyle=":")
ax_mod_fir.axvline(ws2, color="gray", linestyle=":")
ax_mod_fir.legend(loc="lower left", fontsize=8)


# %%
#%% ============================================================
# 4. RESPUESTA AL IMPULSO (COEFICIENTES b)
# ============================================================

plt.figure(11, figsize=(10, 4))
plt.plot(b_win_boxcar,   linewidth=1.2, label='Boxcar')
plt.plot(b_win_hamming,  linewidth=1.2, label='Hamming')
plt.plot(b_win_blackman, linewidth=1.2, label='Blackman')
plt.legend()
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.title("Respuesta al impulso causal h[n] (Ventanas)")
plt.grid(True)


# %%
#%% ============================================================
# 5. FILTRADO DEL ECG CON LOS FILTROS POR VENTANAS
# ============================================================

ECG_fir_boxcar   = signal.filtfilt(b_win_boxcar,   [1.0], ecg_one_lead)
ECG_fir_hamming  = signal.filtfilt(b_win_hamming,  [1.0], ecg_one_lead)
ECG_fir_blackman = signal.filtfilt(b_win_blackman, [1.0], ecg_one_lead)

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
    plt.plot(zoom_region, ECG_fir_boxcar[inicio:fin],   label='FIR Boxcar')
    plt.plot(zoom_region, ECG_fir_hamming[inicio:fin],  label='FIR Hamming')
    plt.plot(zoom_region, ECG_fir_blackman[inicio:fin], label='FIR Blackman')

    plt.title(f'Filtrado FIR (Ventanas) del ECG de {inicio} a {fin}')
    plt.ylabel('Adimensional')
    plt.xlabel('Muestras (#)')
    plt.legend()
    plt.gca().set_yticks(())
    plt.show()


# %%
#%% ============================================================
# FILTRADO DE LA SEÑAL ECG CON FILTROS FIR
# ============================================================


ECG_f_boxcar = signal.lfilter(b_win_boxcar, 1, ecg_one_lead)
ECG_f_blackman = signal.lfilter(b_win_blackman, 1, ecg_one_lead)
ECG_f_hamming = signal.lfilter(b_win_hamming, 1, ecg_one_lead)


# %%
#%% ============================================================
# REGIONES DE INTERÉS CON RUIDO (FILTROS FIR)
# ============================================================

cant_muestras = ecg_one_lead.shape[0]

regs_interes = (
    [4000, 5500],  # muestras
    [10e3, 11e3],  # muestras
)

for ii in regs_interes:

  # Intervalo limitado de 0 a cant_muestras
  inicio = int(max(0, ii[0]))
  fin = int(min(cant_muestras, ii[1]))

  zoom_region = np.arange(inicio, fin)

  plt.figure(figsize=(12, 5))

  # Señal Original
  plt.plot(
      zoom_region,
      ecg_one_lead[inicio:fin],
      label='ECG original',
      linewidth=1.5,
      alpha=0.6,
  )

  # Graficado directo de las señales filtradas (con su retardo natural)
  plt.plot(
      zoom_region,
      ECG_f_boxcar[inicio:fin],
      label='FIR Boxcar',
      linewidth=1.2,
  )

  plt.plot(
      zoom_region,
      ECG_f_blackman[inicio:fin],
      label='FIR Blackman',
      linewidth=1.2,
  )

  plt.plot(
      zoom_region,
      ECG_f_hamming[inicio:fin],
      label='FIR Hamming',
      linewidth=1.2,
  )

  plt.title(
      'ECG FIR filtering example from ' + str(inicio) + ' to ' + str(fin)
  )

  plt.ylabel('Adimensional')
  plt.xlabel('Muestras (#)')

  axes_hdl = plt.gca()
  axes_hdl.legend()
  axes_hdl.set_yticks(())

  plt.show()


# %%

# ============================================================

taps_ls = 4001   # impar -> Tipo I

# stop inf | trans | pasa | trans | stop sup
bands_ls   = [0, ws1,   ws1, wp1,   wp1, wp2,   wp2, ws2,   ws2, fs_ecg/2]
desired_ls = [0, 0,     0,   1,     1,   1,     1,   0,     0,   0]
pesos_ls   = [100, 0.1, 1, 0.1, 1]

b_fir_ls = signal.firls(taps_ls, bands_ls, desired_ls,
                        weight=pesos_ls, fs=fs_ecg)

#%% Graficar respuesta en frecuencia de firls usando calc_resp_fir
fig_ls_axes = plt.subplots(
    2, 1, sharex=True, num=12,
    figsize=(10, 7), constrained_layout=True
)

calc_resp_fir(b_fir_ls, 'FIR LS', fig_ls_axes)

(fig_ls, (ax_mod_ls, ax_fase_ls)) = fig_ls_axes

# Plantilla sobre el gráfico de módulo
ax_mod_ls.add_patch(Rectangle((0, -att), ws1, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2, label='Plantilla'))
ax_mod_ls.add_patch(Rectangle((wp1, y_min), wp2 - wp1, -ripple - y_min, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))
ax_mod_ls.add_patch(Rectangle((ws2, -att), fs_ecg / 2 - ws2, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))

ax_mod_ls.axvline(ws1, color="gray", linestyle=":")
ax_mod_ls.axvline(wp1, color="gray", linestyle=":")
ax_mod_ls.axvline(wp2, color="gray", linestyle=":")
ax_mod_ls.axvline(ws2, color="gray", linestyle=":")
ax_mod_ls.legend(loc="lower left", fontsize=8)


# %%
#%% ============================================================
# 6. FILTRADO CAUSAL DE LA SEÑAL ECG CON lfilter (FIR LS)
# ============================================================

ECG_fir_ls_causal = signal.lfilter(b_fir_ls, [1.0], ecg_one_lead)
retardo_ls = (taps_ls - 1) // 2  # Retardo constante en muestras
cant_muestras = ecg_one_lead.shape[0]

# --- A) REGIONES DE INTERÉS CON RUIDO (en muestras) ---
regs_ruido = (
    [4000, 5500],       # Interferencia de alta frecuencia + deriva
    [10e3, 11e3],       # Latido ectópico / artefacto de gran amplitud
    [18e3, 20e3],       # Tramo adicional con ruido de línea / muscular
    [45e3, 47e3],       # Variación brusca de línea de base
)

for ii in regs_ruido:
    inicio = int(max(0, ii[0]))
    fin = int(min(cant_muestras, ii[1]))
    zoom_region = np.arange(inicio, fin)

    plt.figure(figsize=(12, 5))
    plt.plot(zoom_region, ecg_one_lead[inicio:fin],
             label='ECG original', linewidth=1.5)

    if fin + retardo_ls < cant_muestras:
        plt.plot(zoom_region, ECG_fir_ls_causal[inicio + retardo_ls : fin + retardo_ls],
                 '--', label=f'FIR LS (lfilter - alineado +{retardo_ls} muestras)', linewidth=1.2)

    plt.title(f'FIR LS (Con ruido) - Muestras {inicio} a {fin}')
    plt.ylabel('Amplitud (adimensional)')
    plt.xlabel('Muestras (#)')
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.show()


# --- B) REGIONES DE INTERÉS SIN RUIDO (en minutos -> muestras) ---
regs_sin_ruido = (
    np.array([5, 5.2]) * 60 * fs_ecg,     # Minuto 5.0 a 5.2 (300.000 a 312.000)
    np.array([12, 12.4]) * 60 * fs_ecg,   # Minuto 12.0 a 12.4 (720.000 a 744.000)
    np.array([15, 15.2]) * 60 * fs_ecg,   # Minuto 15.0 a 15.2 (900.000 a 912.000)
)

for ii in regs_sin_ruido:
    inicio = int(max(0, ii[0]))
    fin = int(min(cant_muestras, ii[1]))
    zoom_region = np.arange(inicio, fin)

    plt.figure(figsize=(12, 5))
    plt.plot(zoom_region, ecg_one_lead[inicio:fin],
             label='ECG original', linewidth=1.5)

    if fin + retardo_ls < cant_muestras:
        plt.plot(zoom_region, ECG_fir_ls_causal[inicio + retardo_ls : fin + retardo_ls],
                 '--', label=f'FIR LS (lfilter - alineado +{retardo_ls} muestras)', linewidth=1.2)

    plt.title(f'FIR LS (Sin ruido) - Muestras {inicio} a {fin}')
    plt.ylabel('Amplitud (adimensional)')
    plt.xlabel('Muestras (#)')
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.show()


# %%
# Remez: diseño + respuesta en frecuencia (todo en la misma celda
# para que Jupyter no cierre la figura antes de graficar)
numtaps = 3000

bandas  = [0, ws1, wp1, wp2, ws2, fs_ecg / 2.0]
deseado = [0, 1, 0]
pesos   = [100, 1, 1]

b_fir_pm = signal.remez(
    numtaps=numtaps,
    bands=bandas,
    desired=deseado,
    weight=pesos,
    fs=fs_ecg,maxiter=2
)

fig_pm_axes = plt.subplots(
    2, 1, sharex=True, num=13,
    figsize=(10, 7), constrained_layout=True
)

calc_resp_fir(b_fir_pm, 'FIR Remez', fig_pm_axes)

(fig_pm, (ax_mod_pm, ax_fase_pm)) = fig_pm_axes

# Plantilla sobre el gráfico de módulo
ax_mod_pm.add_patch(Rectangle((0, -att), ws1, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2, label='Plantilla'))
ax_mod_pm.add_patch(Rectangle((wp1, y_min), wp2 - wp1, -ripple - y_min, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))
ax_mod_pm.add_patch(Rectangle((ws2, -att), fs_ecg / 2 - ws2, y_max + att, facecolor="red", alpha=0.12, edgecolor="red", hatch="xxx", linewidth=1.2))

ax_mod_pm.axvline(ws1, color="gray", linestyle=":")
ax_mod_pm.axvline(wp1, color="gray", linestyle=":")
ax_mod_pm.axvline(wp2, color="gray", linestyle=":")
ax_mod_pm.axvline(ws2, color="gray", linestyle=":")
ax_mod_pm.legend(loc="lower left", fontsize=8)

plt.show()