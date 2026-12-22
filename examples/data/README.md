# Material data of the examples

| file | content | source |
|---|---|---|
| `TiO2.csv`, `SiO2.csv` | complex permittivity vs energy (eV) | literature datasets (refractiveindex.info) |
| `gold.csv` | complex permittivity vs energy (eV) | literature |
| `epsr_GaP.dat`, `epsi_GaP.dat` | Quantum ESPRESSO `epsilon.x` output | first-principles calculation |
| `TaTO.csv`, `TaTO_Oi.csv`, `TaTO_VTi.csv`, `TaTO_VTi_Oi.csv` | complex permittivity (energy, eps) of Ta:TiO2 with 6 cat.% Ta, 9 cat.% Ta + O interstitial, 16 cat.% Ta + Ti vacancy, 16 cat.% Ta + Ti vacancy + O interstitial | Quantum ESPRESSO, L. Bursi et al. (TaTO); converted from the `epsr_*` / `epsi_*` files (2TaTO, 3TaTO+Oi, 5TaTO+Vti, 5TaTO+Vti+Oi) |
| `takagi2017_Ag_R.csv` | reflectance vs photon energy of a 41 nm Ag film in the Kretschmann geometry (digitized) | Takagi et al., 2017 (reference data of Fig. 5b, `tutorial3.ipynb`) |
| `TiO2_ALD_siefke.csv` | complex permittivity (energy, eps) of an ALD TiO2 film, 0.01-10.3 eV | Siefke et al. (ALD film), used in `elipsometry.ipynb` |
| `ITO_drude_fit.csv` | complex permittivity (energy, eps) of ITO, Drude fit of measured data, up to 3.3 eV | measured data (Drude fit), used in `elipsometry.ipynb` |
