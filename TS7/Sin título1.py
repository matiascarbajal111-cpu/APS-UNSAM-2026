import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Plano Z: Polos y Ceros
# ---------------------------------------------------------
zeros = np.array([1.0, -1.0])
poles = np.array([0.0, 0.0])  # Polo doble en 0

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Dibujar círculo unitario
theta = np.linspace(0, 2*np.pi, 300)
ax[0].plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.5, label='Círculo unitario')
ax[0].axhline(0, color='gray', linestyle=':', linewidth=0.8)
ax[0].axvline(0, color='gray', linestyle=':', linewidth=0.8)

# Graficar polos y ceros
ax[0].scatter(np.real(zeros), np.imag(zeros), s=100, facecolors='none', edgecolors='r', linewidth=2, label='Ceros (z = ±1)', zorder=3)
ax[0].scatter(np.real(poles), np.imag(poles), s=100, marker='x', color='blue', linewidth=2, label='Polos (z = 0, doble)', zorder=3)

ax[0].set_title('Plano Z: Polos y Ceros')
ax[0].set_xlabel('Re{z}')
ax[0].set_ylabel('Im{z}')
ax[0].set_aspect('equal', 'box')
ax[0].set_xlim([-1.5, 1.5])
ax[0].set_ylim([-1.5, 1.5])
ax[0].grid(True, which='both', linestyle='--', alpha=0.5)
ax[0].legend(loc='upper right')

# ---------------------------------------------------------
# 2. Respuesta de Magnitud |H(Omega)|
# ---------------------------------------------------------
Omega = np.linspace(0, np.pi, 500)
H_mag = 2 * np.abs(np.sin(Omega))

ax[1].plot(Omega, H_mag, 'b-', linewidth=2, label=r'$|H(\Omega)| = 2|\sin(\Omega)|$')

# Puntos destacados
ax[1].plot([0, np.pi], [0, 0], 'ro', label='Ceros en $\Omega=0, \pi$')
ax[1].plot(np.pi/2, 2, 'go', label=r'Máximo en $\Omega=\pi/2$ (val=2)')

ax[1].set_title(r'Respuesta en Frecuencia $|H(\Omega)|$')
ax[1].set_xlabel(r'$\Omega$ [rad/muestra]')
ax[1].set_ylabel(r'$|H(\Omega)|$')
ax[1].set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax[1].set_xticklabels(['$0$', r'$\frac{\pi}{4}$', r'$\frac{\pi}{2}$', r'$\frac{3\pi}{4}$', r'$\pi$'])
ax[1].set_ylim([-0.1, 2.3])
ax[1].grid(True, linestyle='--', alpha=0.5)
ax[1].legend(loc='upper right')

plt.tight_layout()
plt.show()