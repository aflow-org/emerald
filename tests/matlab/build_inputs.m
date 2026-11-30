% BUILD_INPUTS  Build the frozen input cases for the EMERALD engine regression tests.
%
% Each case is saved to tests/inputs/<name>.mat with the variables
%   fn          name of the engine function to call (RTA, SpecularAmplitudes, ...)
%   args        1xN cell with the input arguments, in call order, exactly in the
%               form the Python front-end (multilayer.py) passes them via matlab.engine:
%               materials = struct of materials already resolved on the energy grid
%               (fields energy, epsx, epsz, type), layers = 1xN cell of structs
%               (epsA, epsB, thickness [nm], type, fg)
%   argnames    names of the arguments (same order as args)
%   outnames    names of the outputs to save
%   description short human-readable description
%   kind        'system' (public engine entry point) or 'unit' (internal function)
%
% Materials are read from tests/emerald_cases/data (copies of the example CSVs) and linearly
% interpolated (real/imag separately) onto each case's energy grid; once
% saved, the inputs are frozen and no longer depend on the CSVs.
%
% The band functions (bands1D, bands2D_*) are intentionally excluded (later phase).

here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));                 % repository root
outdir = fullfile(root, 'tests', 'inputs');
if ~exist(outdir, 'dir'); mkdir(outdir); end
delete(fullfile(outdir, '*.mat'));

cf  = 5067730.716156395;   % eV -> 1/m, e/(hbar c) (same as the engine and emerald/constants.py)
deg = pi/180;

tab.TaC_RT   = read_csv(fullfile(root, 'tests/emerald_cases/data/TaC_drude_RT.csv'));
tab.TaC_HT   = read_csv(fullfile(root, 'tests/emerald_cases/data/TaC_drude_HT.csv'));
tab.SiC_L    = read_csv(fullfile(root, 'tests/emerald_cases/data/SiC_lorentz.csv'));
tab.Ag       = read_csv(fullfile(root, 'tests/emerald_cases/data/Ag_drude.csv'));
tab.SiC_300K = read_csv(fullfile(root, 'tests/emerald_cases/data/SiC_300K.csv'));   % anisotropic

RTA_out  = {'R','T','A','signs','SGlobal','rAll'};
RTA_args = {'Lambda','periods','materials','top_layers','interior_layers','bottom_layers', ...
            'energy','kpar','eps_in','eps_out','halfnpw','pol'};
SA_out   = {'rp0','rs0','Kxn0'};
SA_args  = RTA_args(1:11);
FTM_out  = {'x','z','Hy','Ex','Ez','Sz','er'};
FTE_out  = {'x','z','Ey','Hx','Hz','Sz','er'};
F_args   = {'Lambda','periods','materials','top_layers','interior_layers','bottom_layers', ...
            'energy','kpar','eps_in','eps_out','halfnpw','nx','nzTot','extL'};

E    = linspace(0.09, 0.13, 41);                  % SiC Reststrahlen band
k0   = E*cf;
none = cell(1, 0);                                 % empty layer list (Python [])

hmmRT  = {L('TaC_RT', 20), L('SiC_L', 20)};
hmmHT  = {L('TaC_HT', 20), L('SiC_L', 20)};
hmmSiC = {L('SiC_L', 20), L('TaC_RT', 20)};

% ---------------- RTA: homogeneous multilayers ---------------------------
c = 0;
c=c+1; C(c) = mk('rta_hmm_tacsic_RT_TM_normal', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 10, mats(tab, E), none, hmmRT, none, E, zeros(size(E)), 1, 1, 0, 'TM'}, ...
    'TaC/SiC RT x10, normal incidence (kpar=0 -> exercises the kx offset), TM');
c=c+1; C(c) = mk('rta_hmm_tacsic_HT_unpol_45', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 10, mats(tab, E), none, hmmHT, none, E, k0*sin(45*deg), 1, 1, 0, 'unpolarized'}, ...
    'TaC/SiC HT x10, 45 deg, unpolarized (TM+TE incoherent)');
c=c+1; C(c) = mk('rta_hmm_sictac_RT_TE_30', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 10, mats(tab, E), none, hmmSiC, none, E, k0*sin(30*deg), 1, 1, 0, 'TE'}, ...
    'SiC/TaC RT x10 (SiC on top), 30 deg, TE');
c=c+1; C(c) = mk('rta_hmm_substrate_polangle30', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 8, mats(tab, E), {L('SiC_L', 50)}, hmmRT, {L('TaC_RT', 100)}, E, k0*sin(20*deg), 1, 2.25, 0, 30}, ...
    'top/bottom layers, eps_out=2.25, 20 deg, polarization = numeric angle 30 deg');
c=c+1; C(c) = mk('rta_hmm_jones', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 10, mats(tab, E), none, hmmRT, none, E, k0*sin(10*deg), 1, 1, 0, [1, 1i]}, ...
    'TaC/SiC RT x10, 10 deg, Jones vector [1, 1i] (circular)');
c=c+1; C(c) = mk('rta_anisotropic_ag_sic300K', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 5, mats(tab, E), none, {L('Ag', 10), L('SiC_300K', 30)}, none, E, k0*sin(30*deg), 1, 1, 0, 'TM'}, ...
    'Ag/SiC(300K, epsx~=epsz) x5, 30 deg, TM');

% evanescent sweep at fixed energy (near-field use case)
E0 = 0.11; nk = 40;
Ef = repmat(E0, 1, nk); kk = linspace(0.1, 60, nk)*E0*cf;
c=c+1; C(c) = mk('rta_evanescent_kx_sweep', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 10, mats(tab, Ef), none, hmmRT, none, Ef, kk, 1, 1, 0, 'TM'}, ...
    'TaC/SiC RT x10, E=0.11 eV, kpar from 0.1 to 60 k0 (evanescent), TM');

% angle sweep at fixed energy (as in Multilayer.rta_angle)
ang = 0:5:85; Ea = repmat(0.105, 1, numel(ang));
c=c+1; C(c) = mk('rta_angle_sweep', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 10, mats(tab, Ea), none, hmmRT, none, Ea, Ea*cf.*sin(ang*deg), 1, 1, 0, 'TM'}, ...
    'TaC/SiC RT x10, E=0.105 eV, angle 0..85 deg, TM');

% ---------------- RTA: grating (Fourier expansion, halfnpw>0) -----------
grat = {struct('epsA', 'SiC_L', 'epsB', 'air', 'thickness', 1000, 'type', 1, 'fg', 0.5)};
c=c+1; C(c) = mk('rta_grating_TM', 'RTA', RTA_args, RTA_out, ...
    {2e-6, 5, mats(tab, E), grat, hmmRT, none, E, k0*sin(20*deg), 1, 1, 5, 'TM'}, ...
    'SiC/air grating (fg=0.5, 1 um) on TaC/SiC x5, Lambda=2 um, halfnpw=5, 20 deg, TM');
c=c+1; C(c) = mk('rta_grating_unpol', 'RTA', RTA_args, RTA_out, ...
    {2e-6, 5, mats(tab, E), grat, hmmRT, none, E, k0*sin(20*deg), 1, 1, 5, 'unpolarized'}, ...
    'as rta_grating_TM but unpolarized');

% ---------------- RTA: analytic sanity case -----------------------------
Es = linspace(0.2, 1.2, 51);
ms = struct('glass', struct('energy', Es, 'epsx', 4*ones(size(Es)), 'epsz', 4*ones(size(Es)), 'type', 2));
c=c+1; C(c) = mk('rta_slab_analytic', 'RTA', RTA_args, RTA_out, ...
    {1e-6, 1, ms, none, {L('glass', 1000)}, none, Es, zeros(size(Es)), 1, 1, 0, 'TM'}, ...
    'single slab eps=4, d=1 um, normal incidence: compare with the Airy formula');

% ---------------- SpecularAmplitudes (ellipsometry) ---------------------
c=c+1; C(c) = mk('spec_hmm_50deg', 'SpecularAmplitudes', SA_args, SA_out, ...
    {1e-6, 10, mats(tab, E), none, hmmRT, none, E, k0*sin(50*deg), 1, 1, 0}, ...
    'TaC/SiC RT x10, 50 deg');
c=c+1; C(c) = mk('spec_hmm_substrate_70deg', 'SpecularAmplitudes', SA_args, SA_out, ...
    {1e-6, 5, mats(tab, E), none, hmmHT, {L('SiC_L', 500)}, E, k0*sin(70*deg), 1, 1, 0}, ...
    'TaC/SiC HT x5 on 500 nm SiC, 70 deg');

% ---------------- field maps (single energy) ----------------------------
Ef1 = 0.11; k01 = Ef1*cf; m1 = mats(tab, Ef1);
c=c+1; C(c) = mk('fields_TM_hmm', 'stackFieldsTM', F_args, FTM_out, ...
    {1e-6, 5, m1, none, hmmRT, none, Ef1, k01*sin(30*deg), 1, 1, 0, 16, 120, 100}, ...
    'TM fields, TaC/SiC RT x5, E=0.11 eV, 30 deg');
c=c+1; C(c) = mk('fields_TM_evanescent', 'stackFieldsTM', F_args, FTM_out, ...
    {1e-6, 5, m1, none, hmmRT, none, Ef1, 20*k01, 1, 1, 0, 16, 120, 100}, ...
    'TM fields, TaC/SiC RT x5, E=0.11 eV, kpar = 20 k0 (VPP regime)');
c=c+1; C(c) = mk('fields_TM_grating', 'stackFieldsTM', F_args, FTM_out, ...
    {2e-6, 3, m1, grat, hmmRT, none, Ef1, k01*sin(20*deg), 1, 1, 5, 32, 120, 300}, ...
    'TM fields, SiC/air grating on TaC/SiC x3, halfnpw=5');
c=c+1; C(c) = mk('fields_TE_hmm', 'stackFieldsTE', F_args, FTE_out, ...
    {1e-6, 5, m1, none, hmmRT, none, Ef1, k01*sin(30*deg), 1, 1, 0, 16, 120, 100}, ...
    'TE fields, TaC/SiC RT x5, E=0.11 eV, 30 deg');
% anisotropic (eps_x ~= eps_z) layers: stackFieldsCore uses eps_z, so its Sz is an
% independent check of the TM eps_z handling of RTA (added 2026-10-19)
Eu = 0.3; mu1 = struct('uni', struct('energy', Eu, 'epsx', 4+0.1i, 'epsz', 9+0.2i, 'type', 2));
c=c+1; C(c) = mk('fields_TM_aniso_slab', 'stackFieldsTM', F_args, FTM_out, ...
    {1e-6, 1, mu1, none, {L('uni', 300)}, none, Eu, Eu*cf*sin(40*deg), 1, 1, 0, 16, 120, 100}, ...
    'TM fields, uniaxial slab eps_x=4+0.1i, eps_z=9+0.2i, 300 nm, E=0.3 eV, 40 deg');
c=c+1; C(c) = mk('fields_TM_aniso_agsic', 'stackFieldsTM', F_args, FTM_out, ...
    {1e-6, 5, m1, none, {L('Ag', 10), L('SiC_300K', 30)}, none, Ef1, k01*sin(30*deg), 1, 1, 0, 16, 120, 100}, ...
    'TM fields, Ag/SiC(300K, epsx~=epsz) x5, E=0.11 eV, 30 deg');

% ---------------- unit cases (internal functions) ------------------------
% Useful for a function-by-function port. NOTE: eig() eigenvectors are not unique
% (order/phase/normalization): for layerMatrix/precompute_indices compare
% invariants (eigenvalues, W*Lambda^2/W) or the downstream S-matrices, not W/V directly.
Lx = 2e-6; hn = 5; kxu = 20*deg; k0u = 0.11*cf; kxv = k0u*sin(kxu);
u = @(name, fn, an, on, a, d) mk(name, fn, an, on, a, d, 'unit');
c=c+1; C(c) = u('unit_precompute_indices', 'precompute_indices', {'P','Q','Lx','Lz','kx','k0'}, ...
    {'Cp','Cq','Pn','Qn','G','Wg','Vg'}, {hn, 0, Lx, Lx, kxv, k0u}, 'harmonic indices + gap W/V');
c=c+1; C(c) = u('unit_fourier1D_multi', 'fourier1D_multi', {'eps1','eps2','f','periods','Lambda','halfnpw','steps_fourier'}, ...
    {'result'}, {[-120+30i; 8.5+0.2i; 1-0.01i], [1; 1; 12+1i], 0.3, 1, Lx, 2*hn, 400}, ...
    'Fourier coefficients of a binary grating (3 energies), uses square() from Signal Proc. Toolbox');
eT1 = fourier1D_multi_safe(root, [8.5+0.2i; -50+5i], [1; 1], 0.5, 1, Lx, 2*hn, 400);
Lc = size(eT1, 2); eT = zeros(Lc, Lc, 2); eT(:, (Lc-1)/2+1, :) = eT1.';
[Cp, Cq] = deal((-hn:hn)' - (-hn:hn), zeros(2*hn+1));
c=c+1; C(c) = u('unit_get_epsconv', 'get_epsconv', {'epsTrasf','Cp','Cq'}, {'epsconv'}, {eT, Cp, Cq}, ...
    'convolution (Toeplitz) matrix from Fourier coefficients, 2 energies');
Kxn = diag(kxv - (-hn:hn)*2*pi/Lx)/k0u;
epsc = toeplitz_test(hn);
c=c+1; C(c) = u('unit_layerMatrix', 'layerMatrix', {'epsconv','Kx','mu'}, {'W','V','Lambda'}, ...
    {epsc, Kxn, 1}, 'layer eigenmodes for a non-trivial convolution matrix');
c=c+1; C(c) = u('unit_boundarySMatrix_R', 'boundarySMatrix', {'epsilon','Kxn','mode'}, {'S'}, ...
    {2.25-1e-3i, Kxn, 'R'}, 'half-space S-matrix, R side');
c=c+1; C(c) = u('unit_boundarySMatrix_T', 'boundarySMatrix', {'epsilon','Kxn','mode'}, {'S'}, ...
    {1-1e-3i, Kxn, 'T'}, 'half-space S-matrix, T side');
rs = RandStream('mt19937ar', 'Seed', 42);
SA = 0.3*(randn(rs, 8, 8, 3) + 1i*randn(rs, 8, 8, 3));
SB = 0.3*(randn(rs, 8, 8, 3) + 1i*randn(rs, 8, 8, 3));
c=c+1; C(c) = u('unit_star2', 'star2', {'SA','SB'}, {'result'}, {SA, SB}, 'Redheffer star product, 3 pages');
dat = repmat(struct('D', 0, 'fg', 1, 'epsA', 1, 'epsB', 1), 1, 3);
dat(1).D = 1000e-9; dat(1).fg = 0.5; dat(1).epsA = 8.5-0.2i; dat(1).epsB = 1-1e-3i;
dat(2).D = 20e-9;   dat(2).epsA = -1200-2e4i; dat(2).epsB = dat(2).epsA;
dat(3).D = 20e-9;   dat(3).epsA = 8.5-0.2i;   dat(3).epsB = dat(3).epsA;
c=c+1; C(c) = u('unit_SMatrix', 'SMatrix', {'data','Lx','Lz','halfnpw','k0','kx'}, {'Stot','comp'}, ...
    {dat, Lx, Lx, hn, k0u, kxv}, 'total S-matrix of grating + 2 homogeneous layers, single energy');

% ---------------- bands (complex k_z map and real bands) ----------------
% bands2D_main uses only epsB.z of the first two layers (current behaviour, frozen here),
% so the layers carry the material in epsB too.
B2_args = {'energy','kx','epsilon_data','layers','fillingFactor','Lx','Lz','P','Q'};
B2_out  = {'atl','field','G'};
Lb = @(key, d) struct('epsA', key, 'epsB', key, 'thickness', d, 'type', 1, 'fg', 1);
Eb = linspace(0.092, 0.128, 7); kb = [0.5 2 10]*0.11*cf;
c=c+1; C(c) = mk('bands2D_hmm_P0', 'bands2D_main', B2_args, B2_out, ...
    {Eb, kb, mats(tab, E), {Lb('TaC_RT', 20), Lb('SiC_L', 20)}, 0.5, 5e-7, 40e-9, 0, 4}, ...
    'complex k_z of TaC/SiC (f=0.5, Lz=40 nm), P=0, Q=4, 7 energies x 3 kx (energies interpolated)');
c=c+1; C(c) = mk('bands2D_aniso_P1', 'bands2D_main', B2_args, B2_out, ...
    {[0.088 0.1 0.115 0.132], kb, mats(tab, E), {Lb('Ag', 10), Lb('SiC_300K', 30)}, 0.25, 2e-7, 40e-9, 1, 3}, ...
    'complex k_z of Ag/SiC_300K (epsz used), f=0.25, P=1, Q=3 (x harmonics); 0.088, 0.132 eV extrapolated (get_epsilon)');
B1_args = {'eps1','eps2','unit_cell','P','Q','relativePath'};
rp = [linspace(0, 0.5, 5)', zeros(5, 1); 0.5*ones(4, 1), linspace(0.125, 0.5, 4)'];
c=c+1; C(c) = mk('bands1D_dielectric', 'bands1D', B1_args, {'res'}, ...
    {1, 8.5, struct('Lx', 500e-9, 'Lz', 500e-9), 1, 2, rp}, ...
    'real bands of an air/eps=8.5 stack (f=0.5) along Gamma-X-M, P=1, Q=2');
c=c+1; C(c) = mk('bands1D_lossy', 'bands1D', B1_args, {'res'}, ...
    {2.25, 8.5+0.3i, struct('Lx', 300e-9, 'Lz', 500e-9), 1, 2, rp}, ...
    'as bands1D_dielectric with a lossy layer (QZ path of eig(A,B)) and Lx ~= Lz');
Nu = 9; Gxu = zeros(Nu, 1); Gzu = (-4:4)'*2*pi/40e-9; k0b = 0.11*cf;
epsu = toeplitz_test(4);
c=c+1; C(c) = u('unit_matD', 'matD', {'k0','Gx','Gz','betaX','epsconv'}, {'M'}, ...
    {k0b, Gxu, Gzu, 3*k0b, epsu}, 'complex-k eigenproblem matrix (4N x 4N)');
c=c+1; C(c) = u('unit_sort_vector', 'sort_vector', {'A'}, {'result','index'}, ...
    {[3+1i; -2-0.5i; 0.1+4i; -0.3-2i; 5-1i; -4+0.2i; 1.5+0.1i; -1-3i]}, ...
    'selection of the forward Bloch solutions (upper half by real part)');

% ---------------- save ---------------------------------------------------
for i = 1:numel(C)
    s = C(i); %#ok<NASGU>
    save(fullfile(outdir, [C(i).name '.mat']), '-struct', 's', '-v7');
end
fprintf('%d input cases written to %s\n', numel(C), outdir);

% ======================================================================
function s = L(key, d)
s = struct('epsA', key, 'epsB', '', 'thickness', d, 'type', 1, 'fg', 1);
end

function c = mk(name, fn, argnames, outnames, args, description, kind)
if nargin < 7; kind = 'system'; end
c = struct('name', name, 'fn', fn, 'argnames', {argnames}, 'outnames', {outnames}, ...
    'args', {args}, 'description', description, 'kind', kind);
end

function t = read_csv(file)
% CSV written by the Python side: energy, complex eps as "(a+bj)".
T = readtable(file, 'TextType', 'string', 'Delimiter', ',');
p = @(col) str2double(erase(T.(col), ["(", ")"]));
t.energy = T.energy(:).';
if any(strcmp(T.Properties.VariableNames, 'eps'))
    t.epsx = p('eps').'; t.epsz = t.epsx;
else
    t.epsx = p('epsx').'; t.epsz = p('epsz').';
end
end

function m = mats(tab, E)
% Resolve every tabulated material onto the grid E (like Python prepare_epsilon)
keys = fieldnames(tab);
for i = 1:numel(keys)
    t = tab.(keys{i});
    m.(keys{i}) = struct('energy', E, 'epsx', ip(t.energy, t.epsx, E), ...
        'epsz', ip(t.energy, t.epsz, E), 'type', 1);
end
m.air = struct('energy', E, 'epsx', ones(size(E)), 'epsz', ones(size(E)), 'type', 2);
end

function y = ip(x, v, xq)
y = interp1(x, real(v), xq, 'linear') + 1i*interp1(x, imag(v), xq, 'linear');
end

function r = fourier1D_multi_safe(root, varargin)
addpath(fullfile(root, 'emerald', 'matlab_engine'));
r = fourier1D_multi(varargin{:});
end

function T = toeplitz_test(hn)
n = 2*hn + 1; c = zeros(1, 2*n-1);
c(n) = 4.5-0.1i;
for p = 1:n-1
    c(n+p) = (3.5-0.1i)*sin(pi*p*0.5)/(pi*p);
    c(n-p) = c(n+p);
end
T = toeplitz(c(n:end), c(n:-1:1));
end
