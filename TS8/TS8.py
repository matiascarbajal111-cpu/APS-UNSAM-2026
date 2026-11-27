import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as sig
import scipy.io as sio
from scipy.interpolate import CubicSpline

# 1. Carga de datos
mat_struct = sio.loadmat('./ECG_TP4.mat')
ecg_one_lead = mat_struct['ecg_lead'].flatten()
fs_ecg = 1000.0

#%% 2. Método 1: Filtros no lineales (Mediana)
b_200 = sig.medfilt(ecg_one_lead, 201)   # 1ra mediana (200 ms)
b_hat = sig.medfilt(b_200, 601)          # 2da mediana (600 ms)

# Señal corregida por mediana
ecg_medfilt = ecg_one_lead - b_hat


#%% 3. Gráfico 1: Registro completo

plt.figure(figsize=(14, 5))
plt.plot(ecg_one_lead, label='ECG original', alpha=0.6, linewidth=0.8)
plt.plot(b_200, label='Primera mediana (201)', linewidth=0.8)
plt.plot(b_hat, label='Segunda mediana (601)', linewidth=1)
plt.plot(ecg_medfilt, label='ECG corregido', linewidth=0.8)

plt.title('ECG completo: Salidas del filtrado por mediana')
plt.xlabel('Muestras (#)')
plt.ylabel('Amplitud')
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()


#%% 4. Regiones de interés con ruido

cant_muestras = ecg_one_lead.shape[0]

regs_interes = (
    [4000, 5500],
    [10e3, 11e3],
)

for ii in regs_interes:

    zoom_region = np.arange(
        np.max([0, ii[0]]),
        np.min([cant_muestras, ii[1]]),
        dtype='uint'
    )

    plt.figure(figsize=(14, 5))

    plt.plot(zoom_region, ecg_one_lead[zoom_region],
             label='ECG original', linewidth=1)

    plt.plot(zoom_region, b_200[zoom_region],
             label='Primera mediana (201)', linewidth=1)

    plt.plot(zoom_region, b_hat[zoom_region],
             label='Segunda mediana (601)', linewidth=1.5)

    plt.plot(zoom_region, ecg_medfilt[zoom_region],
             label='ECG corregido', linewidth=1)

    plt.title('ECG con ruido: muestras ' + str(ii[0]) + ' a ' + str(ii[1]))
    plt.ylabel('Amplitud')
    plt.xlabel('Muestras (#)')
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


#%% 5. Regiones de interés sin ruido

regs_interes = (
    np.array([5, 5.2]) * 60 * fs_ecg,
    np.array([12, 12.4]) * 60 * fs_ecg,
    np.array([15, 15.2]) * 60 * fs_ecg,
)

for ii in regs_interes:

    zoom_region = np.arange(
        np.max([0, ii[0]]),
        np.min([cant_muestras, ii[1]]),
        dtype='uint'
    )

    plt.figure(figsize=(14, 5))

    plt.plot(zoom_region, ecg_one_lead[zoom_region],
             label='ECG original', linewidth=1)

    plt.plot(zoom_region, b_200[zoom_region],
             label='Primera mediana (201)', linewidth=1)

    plt.plot(zoom_region, b_hat[zoom_region],
             label='Segunda mediana (601)', linewidth=1.5)

    plt.plot(zoom_region, ecg_medfilt[zoom_region],
             label='ECG corregido', linewidth=1)

    plt.title('ECG sin ruido: muestras ' + str(ii[0]) + ' a ' + str(ii[1]))
    plt.ylabel('Amplitud')
    plt.xlabel('Muestras (#)')
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()

    


# 1. Ubicación de ventanas isoeléctricas PQ (60 ms a 40 ms antes de cada QRS)
qrd_det = mat_struct['qrs_detections'].flatten()
cant_muestras = len(ecg_one_lead)

start_win = qrd_det - 60
end_win = qrd_det - 40

# Filtrar índices válidos dentro de los límites del registro
valido = (start_win >= 0) & (end_win < cant_muestras)
qrd_det_val = qrd_det[valido]
start_win = start_win[valido]
end_win = end_win[valido]

# Promedio en cada ventana PQ sobre la señal cruda (ecg_one_lead)
pq_hat = np.array([np.mean(ecg_one_lead[a:b]) for a, b in zip(start_win, end_win)])
pq_t_hat = np.array([np.mean([a, b]) for a, b in zip(start_win, end_win)])

# 2. Interpolación por Splines Cúbicos
cs = CubicSpline(pq_t_hat, pq_hat, bc_type='natural')
b_hat_spline = cs(np.arange(cant_muestras))  # Línea de base estimada

# 3. Señal ECG limpia estimada (x_hat = s - b_hat)
ecg_spline = ecg_one_lead - b_hat_spline

#%% Gráfico 1: Registro completo
plt.figure(figsize=(14, 5))
plt.plot(ecg_one_lead, label='ECG original ($s$)', alpha=0.6, linewidth=0.8)
plt.plot(b_hat_spline, color='red', label='Línea de base Spline ($\\hat{b}_{spline}$)', linewidth=1.2)
plt.plot(ecg_spline, color='purple', label='ECG filtrado ($\\hat{x} = s - \\hat{b}_{spline}$)', linewidth=0.8)
plt.title('ECG completo: Original, Línea de Base Spline y Señal Filtrada')
plt.xlabel('Muestras (#)')
plt.ylabel('Amplitud')
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()

#%% Gráfico 2: Regiones de interés con ruido
regs_interes_ruido = (
    [4000, 5500],
    [10e3, 11e3],
)

for ii in regs_interes_ruido:
    inicio = int(np.max([0, ii[0]]))
    fin = int(np.min([cant_muestras, ii[1]]))
    zoom_region = np.arange(inicio, fin, dtype='uint')
    
    mask_nodos = (pq_t_hat >= inicio) & (pq_t_hat < fin)
    mask_qrs = (qrd_det_val >= inicio) & (qrd_det_val < fin)

    fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    # Panel superior: ECG original + picos QRS + nodos PQ + línea de base estimada
    axs[0].plot(zoom_region, ecg_one_lead[zoom_region], label='ECG original ($s$)', linewidth=1.2, alpha=0.8)
    axs[0].plot(qrd_det_val[mask_qrs], ecg_one_lead[qrd_det_val[mask_qrs]], 'xr', markersize=7, label='Detección QRS ($qrd\\_det$)')
    axs[0].plot(pq_t_hat[mask_nodos], pq_hat[mask_nodos], 'go', markersize=6, label='Nodos PQ ($pq\\_hat$)')
    axs[0].plot(zoom_region, b_hat_spline[zoom_region], 'r-', linewidth=2, label='Línea de base Spline ($\\hat{b}_{spline}$)')
    axs[0].set_title(f'Región con ruido ({inicio} a {fin} muestras) - Detecciones QRS, Nodos PQ y Línea de Base')
    axs[0].set_ylabel('Amplitud')
    axs[0].grid(True, alpha=0.4)
    axs[0].legend(loc='upper right')

    # Panel inferior: Señal filtrada resultante
    axs[1].plot(zoom_region, ecg_spline[zoom_region], color='purple', linewidth=1.2, label='ECG filtrado ($\\hat{x} = s - \\hat{b}_{spline}$)')
    axs[1].axhline(0, color='black', linestyle=':', linewidth=1)
    axs[1].set_title('Señal ECG filtrada por Cubic Spline')
    axs[1].set_xlabel('Muestras (#)')
    axs[1].set_ylabel('Amplitud')
    axs[1].grid(True, alpha=0.4)
    axs[1].legend(loc='upper right')

    plt.tight_layout()
    plt.show()

#%% Gráfico 3: Regiones de interés sin ruido (minutos a muestras)
fs_ecg = 1000.0
regs_interes_sin_ruido = (
    np.array([5, 5.2]) * 60 * fs_ecg,
    np.array([12, 12.4]) * 60 * fs_ecg,
    np.array([15, 15.2]) * 60 * fs_ecg,
)

for ii in regs_interes_sin_ruido:
    inicio = int(np.max([0, ii[0]]))
    fin = int(np.min([cant_muestras, ii[1]]))
    zoom_region = np.arange(inicio, fin, dtype='uint')
    
    mask_nodos = (pq_t_hat >= inicio) & (pq_t_hat < fin)
    mask_qrs = (qrd_det_val >= inicio) & (qrd_det_val < fin)

    fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    # Panel superior: ECG original + picos QRS + nodos PQ + línea de base estimada
    axs[0].plot(zoom_region, ecg_one_lead[zoom_region], label='ECG original ($s$)', linewidth=1.2, alpha=0.8)
    axs[0].plot(qrd_det_val[mask_qrs], ecg_one_lead[qrd_det_val[mask_qrs]], 'xr', markersize=7, label='Detección QRS ($qrd\\_det$)')
    axs[0].plot(pq_t_hat[mask_nodos], pq_hat[mask_nodos], 'go', markersize=6, label='Nodos PQ ($pq\\_hat$)')
    axs[0].plot(zoom_region, b_hat_spline[zoom_region], 'r-', linewidth=2, label='Línea de base Spline ($\\hat{b}_{spline}$)')
    axs[0].set_title(f'Región sin ruido ({inicio} a {fin} muestras) - Detecciones QRS, Nodos PQ y Línea de Base')
    axs[0].set_ylabel('Amplitud')
    axs[0].grid(True, alpha=0.4)
    axs[0].legend(loc='upper right')

    # Panel inferior: Señal filtrada resultante
    axs[1].plot(zoom_region, ecg_spline[zoom_region], color='purple', linewidth=1.2, label='ECG filtrado ($\\hat{x} = s - \\hat{b}_{spline}$)')
    axs[1].axhline(0, color='black', linestyle=':', linewidth=1)
    axs[1].set_title('Señal ECG filtrada por Cubic Spline')
    axs[1].set_xlabel('Muestras (#)')
    axs[1].set_ylabel('Amplitud')
    axs[1].grid(True, alpha=0.4)
    axs[1].legend(loc='upper right')

    plt.tight_layout()
    plt.show()

qrs_p1 = mat_struct['qrs_pattern1'].flatten() * 1.0
qrs_detections = mat_struct['qrs_detections'].flatten()

# 1. Filtrado adaptado y normalización en valor absoluto
qrs_p1_matched = sig.lfilter(qrs_p1[::-1], 1.0, ecg_spline)
qrs_p1_matched = (qrs_p1_matched - np.mean(qrs_p1_matched)) / np.std(qrs_p1_matched)
qrs_p1_matched = np.abs(qrs_p1_matched)

# Señal del matched ya alineada (-70 muestras)
matched_alineado = qrs_p1_matched[70:]

ecg_filtrado_spline = (ecg_spline - np.mean(ecg_spline)) / np.std(ecg_spline)

# 2. Detección de picos directamente sobre el matched absoluto alineado
mis_qrs, _ = sig.find_peaks(matched_alineado, height=1.5, distance=300)

# 3. Gráfico completo con los picos marcados sobre el matched absoluto
plt.figure(figsize=(14, 4))
plt.plot(ecg_filtrado_spline, label='ECG filtrado Spline (normalizado)', alpha=0.6, linewidth=0.8)
plt.plot(matched_alineado, color='orange', label='Salida Filtro Adaptado |y[n]| (alineada)', alpha=0.9, linewidth=0.9)
plt.plot(mis_qrs, matched_alineado[mis_qrs], 'rx', markersize=7, label='Picos detectados en Matched')
plt.axhline(1.5, color='red', linestyle='--', linewidth=1, label='Umbral (height = 1.5)')
plt.title('Detección de picos sobre la salida absoluta del Filtro Adaptado')
plt.xlabel('Muestras (#)')
plt.ylabel('Amplitud normalizada')
plt.grid(True, alpha=0.4)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()



####################################################


# 3. Función de evaluación contra qrs_detections
def evaluar_detector(senal_det, referencias, umbral, dist_min=300, tolerancia=50):
    detecciones, _ = sig.find_peaks(senal_det, height=umbral, distance=dist_min)

    TP = 0
    usados = np.zeros(len(detecciones), dtype=bool)
    fn_idx = []  # Índices de latidos reales no detectados

    for ref in referencias:
        diffs = np.abs(detecciones - ref)
        if len(diffs) > 0:
            idx_min = np.argmin(diffs)
            if diffs[idx_min] <= tolerancia and not usados[idx_min]:
                TP += 1
                usados[idx_min] = True
            else:
                fn_idx.append(ref)
        else:
            fn_idx.append(ref)

    FN = len(referencias) - TP
    FP = np.sum(~usados)
    fp_idx = detecciones[~usados]  # Posiciones de falsos positivos

    se = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    vpp = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    f1 = 2 * (se * vpp) / (se + vpp) if (se + vpp) > 0 else 0.0

    return detecciones, TP, FN, FP, se, vpp, f1, np.array(fn_idx), fp_idx

# 4. Ejecución con un umbral estándar (ej. umbral = 1.5)
umbral_elegido = 1.5
mis_qrs, TP, FN, FP, se, vpp, f1, fn_idx, fp_idx = evaluar_detector(
    matched_alineado, qrs_detections, umbral=umbral_elegido, dist_min=300, tolerancia=50
)

print(f"=== Desempeño del Detector por Filtro Adaptado (Umbral = {umbral_elegido}) ===")
print(f"Latidos de referencia (qrs_detections): {len(qrs_detections)}")
print(f"Latidos detectados (mis_qrs):           {len(mis_qrs)}")
print(f"Verdaderos Positivos (TP):              {TP}")
print(f"Falsos Negativos (FN):                  {FN}")
print(f"Falsos Positivos (FP):                  {FP}")
print(f"Sensibilidad (Se):                      {se * 100:.2f} %")
print(f"Valor Predictivo Positivo (VPP):        {vpp * 100:.2f} %")
print(f"F1-Score:                               {f1 * 100:.2f} %\n")

# 5. Barrido de umbrales para ver el compromiso Se vs VPP
print("=== Barrido de Umbrales ===")
print(f"{'Umbral':>8} | {'TP':>5} | {'FN':>5} | {'FP':>5} | {'Se (%)':>8} | {'VPP (%)':>8} | {'F1 (%)':>8}")
print("-" * 62)
for u in [1.0, 1.2, 1.5, 1.8, 2.0, 2.5]:
    _, tp_u, fn_u, fp_u, se_u, vpp_u, f1_u, _, _ = evaluar_detector(
        matched_alineado, qrs_detections, umbral=u
    )
    print(f"{u:8.1f} | {tp_u:5d} | {fn_u:5d} | {fp_u:5d} | {se_u*100:8.2f} | {vpp_u*100:8.2f} | {f1_u*100:8.2f}")

# 6. Gráfico de detalle mostrando aciertos (TP) y errores (FN / FP)
inicio, fin = 9000, 12500
muestras = np.arange(inicio, fin)

ref_zoom = qrs_detections[(qrs_detections >= inicio) & (qrs_detections < fin)]
det_zoom = mis_qrs[(mis_qrs >= inicio) & (mis_qrs < fin)]
fn_zoom  = fn_idx[(fn_idx >= inicio) & (fn_idx < fin)]
fp_zoom  = fp_idx[(fp_idx >= inicio) & (fp_idx < fin)]

fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

# Panel superior: ECG Spline con referencias vs detecciones
axs[0].plot(muestras, ecg_filtrado_spline[inicio:fin], label='ECG Spline (normalizado)', alpha=0.85, linewidth=1.1)
axs[0].plot(ref_zoom, ecg_filtrado_spline[ref_zoom], 'go', markersize=8, fillstyle='none', label='Referencia (qrs_detections)')
axs[0].plot(det_zoom, ecg_filtrado_spline[det_zoom], 'rx', markersize=7, label='Detectados (mis_qrs)')
if len(fn_zoom) > 0:
    axs[0].plot(fn_zoom, ecg_filtrado_spline[fn_zoom], 'ks', markersize=8, fillstyle='none', label='Falso Negativo (FN)')
axs[0].set_title(f'Comparación de detecciones contra qrs_detections (Muestras {inicio} a {fin})')
axs[0].set_ylabel('Amplitud norm.')
axs[0].grid(True, alpha=0.4)
axs[0].legend(loc='upper right')

# Panel inferior: Salida absoluta del filtro adaptado y picos detectados
axs[1].plot(muestras, matched_alineado[inicio:fin], color='orange', linewidth=1.1, label='Salida Filtro Adaptado |y[n]|')
axs[1].plot(det_zoom, matched_alineado[det_zoom], 'rx', markersize=7, label='Picos detectados')
axs[1].axhline(umbral_elegido, color='red', linestyle='--', linewidth=1, label=f'Umbral = {umbral_elegido}')
axs[1].set_title('Picos detectados sobre la salida del Filtro Adaptado')
axs[1].set_xlabel('Muestras (#)')
axs[1].set_ylabel('Amplitud norm.')
axs[1].grid(True, alpha=0.4)
axs[1].legend(loc='upper right')

plt.tight_layout()
plt.show()