import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

k = 2
plt.figure(figsize=(8,8))
data = sp.io.loadmat('out.mat')
Nlevels = data.get('Nlevels', 6)
jobid = data['jobid'][0]
atl = np.array(data['atl'])
Lx = data['Lx'].flatten()
kx = data['kx'].flatten()
energy = data['energy'].flatten()
atlr = atl.real
altim = np.abs(atl.imag)

Z = np.exp(-k*altim)
kxr = kx/(2*np.pi/Lx)
fig, ax = plt.subplots()
plt.imshow(Z, cmap='gray', origin='lower', aspect='auto',
           extent=[kxr.min(), kxr.max(), energy.min(), energy.max()], interpolation='spline16')
# Set labels for X and Y axes
# plt.ylim([0,0.5])
plt.xlabel('$\\widetilde{k}_x$', fontsize=18)
plt.ylabel('Energy (eV)', fontsize=18)
n_periods = 10
all_kz_levels = np.arange(1,n_periods)/(2*n_periods)
kz_levels = all_kz_levels[0:Nlevels]
# edge_colors = ['#f50e03', '#3db153', '#162d68', '#6d7be3']
# edge_colors = ['#3db153', '#162d68', '#6d7be3']
# edge_colors = ['#508674']
edge_colors = ['#f50e03', '#55392b', '#162d68']
my_colors = ['#08306b', '#2171b5', '#6baed6', '#46969c','#8598a3', '#fc9272', '#dd5c00']
# my_colors = ['#4361ee', '#eecf44', '#a2b1f6', '#1130bb', '#000000', '#d2af14' ]
cmap = mcolors.ListedColormap(my_colors)
contour = plt.contour(kxr, energy, atlr, levels=kz_levels, linewidths=2, cmap=cmap)
cbar = plt.colorbar(contour)
cbar.outline.set_visible(False)
tick_labels = [f"$m=${n}" for n in range(0,Nlevels)]
cbar.set_ticklabels(tick_labels)
plt.rcParams.update({'font.size': 16})
for line in cbar.lines:
    line.set_linewidth(5)  # thicker lines in the colorbar only

# Lx = 5e-7
lines = np.arange(0,6,dtype=float)
lines[0] = 0.01
# Output of print [0 0 2 3 4 5]
# plt.vlines(list(lines),ymin=0, ymax=2.3, color='k', linewidth=2)
plt.ylim([energy[1], energy[-1]])
# plt.ylim([0.5,0.6])
plt.xlim([0,kxr[-1]])
plt.tight_layout()
plt.savefig('grafico.png', dpi=800)
if jobid:
    path_plot = f"../../plots/{jobid}.png"
    print(path_plot)
    plt.savefig(path_plot, dpi=800)

plt.show()
