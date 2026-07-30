import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

data = sp.io.loadmat('out.mat')
atl = data['atl']
Lx = data['Lx']
kx = data['kx'].flatten()
energy2 = data['energy2'].flatten()
jobid = data['jobid']
plt.figure(figsize=(8,8))
k = 2
atl = np.array(atl)
atlr = atl.real
altim = np.abs(atl.imag)
Z = np.exp(-k*altim)
fig, ax = plt.subplots()
plt.imshow(Z, cmap='gray', origin='lower', aspect='auto',
           extent=[kx.min(), kx.max(), energy2.min(), energy2.max()], interpolation='spline16')
# Set labels for X and Y axes
# plt.ylim([0,0.5])
plt.xlabel('$k_x$', fontsize=18)
plt.ylabel('Energy (eV)', fontsize=18)
periodi = 10
livelli = np.arange(1,periodi)/(2*periodi)
# edge_colors = ['#f50e03', '#3db153', '#162d68', '#6d7be3']
# edge_colors = ['#3db153', '#162d68', '#6d7be3']
# edge_colors = ['#508674']
edge_colors = ['#f50e03', '#55392b', '#162d68']
my_colors = ['#08306b', '#2171b5', '#6baed6', '#46969c','#8598a3', '#fc9272', '#dd5c00']
# my_colors = ['#4361ee', '#eecf44', '#a2b1f6', '#1130bb', '#000000', '#d2af14' ]
cmap = mcolors.ListedColormap(my_colors)
contour = plt.contour(kx, energy2, atlr, levels=livelli, linewidths=2, cmap=cmap)
cbar = plt.colorbar(contour)
cbar.outline.set_visible(False)
etichette = [f"$m=${n}" for n in range(0,6)]
# cbar.set_ticklabels(etichette)
plt.rcParams.update({'font.size': 16})
# for line in cbar.lines:
#     line.set_linewidth(5)  # spessore solo nella colorbar

# Lx = 5e-7
lines = np.arange(1,8)*2*np.pi/Lx
plt.vlines(list(lines),ymin=0, ymax=2.3, color='r')
plt.ylim([energy2[0], energy2[-1]])
# plt.ylim([0.5,0.6])
plt.xlim([0,4e7])
plt.tight_layout()
plt.savefig('grafico.png', dpi=800)
if jobid:
    plt.savefig(f'../plots/{jobid}.png', dpi=800)

plt.show()
