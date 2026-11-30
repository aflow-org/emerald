function [x, z, U, V, W, Sz, er] = stackFieldsCore(pol, Lambda, periods, materials, ...
    top_layers, interior_layers, bottom_layers, energy, kpar, eps_in, eps_out, ...
    halfnpw, nx, nzTot, extL)
%STACKFIELDSCORE  Near-field maps inside a 1D-periodic multilayer (single energy, single k_par).
%
%   Shared engine behind stackFieldsTM.m and stackFieldsTE.m. The structure is
%   described as a sequence of "regions": the incidence half-space (eps_in), the
%   physical layers (top + interior*periods + bottom) and the exit half-space
%   (eps_out). The two half-spaces are given a finite thickness extL [nm] only so
%   that the incident/reflected and transmitted fields can be sampled.
%
%   Each region is expanded on 2*halfnpw+1 Floquet harmonics exp(1i*Kx_p*x),
%   with Kx_p = kpar - p*2*pi/Lambda (same harmonic ordering as the rest of the
%   engine: precompute_indices.m). Inside each region the z-dependence is solved
%   as an eigenvalue problem; regions are then chained with Redheffer star
%   products (star2.m) of elementary "slab" and "interface" scattering matrices,
%   and the mode amplitudes in every region are recovered from the partial
%   left/right products.
%
%   Time convention exp(-1i*omega*t): materials are used as stored (Im(eps) > 0
%   means loss). Normalised fields are used throughout: H stands for Z0*H, so E
%   and H share the same units.
%
%   pol = 'TM' :  U = Hy, V = Ex, W = Ez     (anisotropic: epsx and epsz used)
%   pol = 'TE' :  U = Ey, V = Hx, W = Hz     (only the in-plane epsx is felt)
%
%   Incident wave: plane wave in the zero order from the eps_in side, with unit
%   electric-field amplitude and zero phase at x = 0 on the first physical
%   interface. Sz is the x-averaged z-component of the Poynting vector,
%   normalised to the incident flux (so Sz = 1 - R in the incidence region and
%   Sz = T in the exit region for a lossless stack).
%
%   er : 2 x (N+2) array, first row = real part of the epsilon component that
%        governs the polarization in material B (epsz for TM, epsx for TE),
%        second row = region thicknesses [m]; same layout as fields_tm.m.

pol = upper(char(pol));
if ~any(strcmp(pol, {'TM', 'TE'}))
    error('stackFieldsCore:pol', 'pol must be ''TM'' or ''TE''.');
end
isTM = strcmp(pol, 'TM');

% ------------------------------------------------------------------ geometry
stack = [top_layers repmat(interior_layers, 1, periods) bottom_layers];
nLay = numel(stack);
tnm   = zeros(1, nLay);
fillB = zeros(1, nLay);
keyA  = cell(1, nLay);
keyB  = cell(1, nLay);
for i = 1:nLay
    s = stack{i};
    tnm(i)   = double(s.thickness);
    fillB(i) = double(s.fg);
    keyA{i}  = char(s.epsA);
    keyB{i}  = char(s.epsB);
end
[exA, ezA, exB, ezB] = lookup_epsilon(materials, string(keyA), string(keyB), 1);

thick = [extL, tnm, extL] * 1e-9;      % region thicknesses [m]
nReg  = nLay + 2;
k0    = energy * 5067730.716156395;     % eV -> 1/m, e/(hbar c) (= emerald/constants.py EV_TO_K0)

% ------------------------------------------------------- Floquet harmonics
[Cp, ~, ~, ~, G] = precompute_indices(halfnpw, 0, Lambda, Lambda, kpar, k0);
Kx  = kpar - G(:, 1);                   % column, physical in-plane wavevectors
Kn  = diag(Kx / k0);                    % normalised
nh  = numel(Kx);
Id  = eye(nh);
p0  = halfnpw + 1;                      % index of the specular (zero) order

% ------------------------------------------------- eigenmodes of each region
modes = cell(1, nReg);
modes{1}    = regionModes(isTM, eps_in,  eps_in,  eps_in,  eps_in,  0, Cp, halfnpw, Kn, Id);
modes{nReg} = regionModes(isTM, eps_out, eps_out, eps_out, eps_out, 0, Cp, halfnpw, Kn, Id);
for i = 1:nLay
    modes{i+1} = regionModes(isTM, exA(i), ezA(i), exB(i), ezB(i), fillB(i), Cp, halfnpw, Kn, Id);
end

% ------------------------------- elementary S-matrices: slab, interface, ...
% Element sequence: slab(1), iface(1|2), slab(2), ..., iface(nReg-1|nReg), slab(nReg).
% Amplitude reference: forward waves at the top of each region, backward
% waves at the bottom, so every propagator is a decaying exponential.
nEl = 2*nReg - 1;
el  = cell(1, nEl);
for r = 1:nReg
    el{2*r-1} = slabS(modes{r}.beta, k0*thick(r), nh);
    if r < nReg
        el{2*r} = interfaceS(modes{r}, modes{r+1}, Id);
    end
end

Sid   = [zeros(nh) Id; Id zeros(nh)];
left  = cell(1, nEl+1);  left{1}      = Sid;
right = cell(1, nEl+1);  right{nEl+1} = Sid;
for k = 1:nEl
    left{k+1} = star2(left{k}, el{k});
end
for k = nEl:-1:1
    right{k} = star2(el{k}, right{k+1});
end

% ------------------------------------------------------------- excitation
if isTM
    amp = sqrt(eps_in);                 % |E| = 1  <=>  |Z0*Hy| = n_in
else
    amp = 1;                            % Ey = 1
end
src = zeros(nh, 1);
src(p0) = amp * exp(-1i * modes{1}.beta(p0) * k0 * thick(1));
incFlux = real(modes{1}.Psi(p0, p0)) * abs(amp)^2;

% ------------------------------------------- mode amplitudes in every region
fwd = zeros(nh, nReg);
bwd = zeros(nh, nReg);
for r = 1:nReg
    [fwd(:, r), ~] = portWaves(left{2*r-1}, right{2*r-1}, src, Id);
    [~, bwd(:, r)] = portWaves(left{2*r},   right{2*r},   src, Id);
end

% ---------------------------------------------------------- field sampling
nzReg = round(nzTot * thick / sum(thick));
nzAll = sum(nzReg);
x   = linspace(-Lambda/2, Lambda/2, nx);
toX = exp(1i * x(:) * Kx.');            % nx x nh, harmonic -> real space

U  = zeros(nx, nzAll);
V  = zeros(nx, nzAll);
W  = zeros(nx, nzAll);
Sz = zeros(1, nzAll);
z  = zeros(1, nzAll);

if isTM, vSign = 1; else, vSign = -1; end   % TE: Hx = -Psi*(...)

col = 0;
zTop = 0;
for r = 1:nReg
    m  = modes{r};
    zl = linspace(0, thick(r), nzReg(r));
    cols = col + (1:nzReg(r));
    if ~isempty(cols)
        down = exp(1i * k0 * m.beta * zl);               % nh x nz
        up   = exp(1i * k0 * m.beta * (thick(r) - zl));
        uh = m.Phi * (down .* fwd(:, r) + up .* bwd(:, r));
        vh = m.Psi * (down .* fwd(:, r) - up .* bwd(:, r));
        wh = m.Wop * uh;
        U(:, cols)  = toX * uh;
        V(:, cols)  = vSign * (toX * vh);
        W(:, cols)  = toX * wh;
        Sz(cols)    = real(sum(conj(uh) .* vh, 1)) / incFlux;
        z(cols)     = zTop + zl;
    end
    col  = col + nzReg(r);
    zTop = zTop + thick(r);
end

if isTM
    er = [0 real(ezB) 0; thick];
else
    er = [0 real(exB) 0; thick];
end
end

% =========================================================================
function m = regionModes(isTM, exA, ezA, exB, ezB, f, Cp, h, Kn, Id)
% Eigenmodes of one region for the requested polarization.
%   U = Phi*(e^{+} a + e^{-} b),  V-like = Psi*(e^{+} a - e^{-} b)
if isTM
    Tinv = stepConvolution(1/exA, 1/exB, f, Cp, h);    % inverse rule for epsx
    Tz   = stepConvolution(ezA,   ezB,   f, Cp, h);    % Laurent rule for epsz
    Wop  = -(Tz \ Kn);                                 % Ez = Wop*Hy
    Op   = Tinv \ (Id + Kn * Wop);                     % Tinv^-1 (I - Kn Tz^-1 Kn)
else
    Ty   = stepConvolution(exA, exB, f, Cp, h);        % eps_yy = eps_xx (uniaxial)
    Wop  = Kn;                                         % Hz = Kn*Ey
    Op   = Ty - Kn^2;
end

if isdiag(Op)
    Phi = Id;
    b2  = diag(Op);
else
    [Phi, D] = eig(Op);
    b2 = diag(D);
end
beta = forwardRoot(b2);

if isTM
    Psi = Tinv * Phi * diag(beta);                     % Ex
else
    Psi = Phi * diag(beta);                            % -Hx
end
m = struct('Phi', Phi, 'Psi', Psi, 'beta', beta, 'Wop', Wop);
end

% -------------------------------------------------------------------------
function T = stepConvolution(valA, valB, f, Cp, h)
% Convolution (Toeplitz) matrix of a binary profile: material B of filling
% fraction f centred at x = 0, material A elsewhere. Exact Fourier
% coefficients of the step profile; the matrix itself is assembled with the
% engine routine get_epsconv.m.
m = (-2*h:2*h).';
if f <= 0 || valA == valB
    c = valA * (m == 0);
elseif f >= 1
    c = valB * (m == 0);
else
    c = zeros(size(m));
    nz = m ~= 0;
    c(nz)  = (valB - valA) * sin(pi * f * m(nz)) ./ (pi * m(nz));
    c(~nz) = f * valB + (1 - f) * valA;
end
L = numel(m);
coeffs = zeros(L, L);
coeffs(:, 2*h+1) = c;
T = get_epsconv(coeffs, Cp, zeros(size(Cp)));
end

% -------------------------------------------------------------------------
function beta = forwardRoot(b2)
% sqrt with the physical branch for exp(-i*omega*t): decaying (Im > 0) or,
% for (numerically) lossless modes, propagating in +z (Re > 0).
beta = sqrt(b2(:));
tol  = 1e-10 * max(abs(beta), realmin);
flip = imag(beta) < -tol | (abs(imag(beta)) <= tol & real(beta) < 0);
beta(flip) = -beta(flip);
beta(beta == 0) = 1e-12;   % grazing-order guard (Psi must stay invertible)
end

% -------------------------------------------------------------------------
function S = slabS(beta, thickN, nh)
% Homogeneous propagation over a region of normalised thickness k0*d.
P = diag(exp(1i * beta * thickN));
O = zeros(nh);
S = [O P; P O];
end

% -------------------------------------------------------------------------
function S = interfaceS(m1, m2, Id)
% Zero-thickness interface between region 1 (above) and region 2 (below):
% continuity of U and of the tangential partner field.
M = m1.Phi \ m2.Phi;
N = m1.Psi \ m2.Psi;
Q = (M + N) \ Id;
t12 = 2 * Q;                 % transmission 1 -> 2
r21 = -Q * (M - N);          % reflection seen from region 2
r12 = M * t12 - Id;          % reflection seen from region 1
t21 = M * (r21 + Id);        % transmission 2 -> 1
S = [r12 t21; t12 r21];
end

% -------------------------------------------------------------------------
function [down, up] = portWaves(SL, SR, src, Id)
% Waves at the cut between the partial products SL (everything above) and
% SR (everything below), for the source src incident from the top and
% nothing incident from the bottom.
L = splitMatrix4(SL);
R = splitMatrix4(SR);
down = (Id - L.S22 * R.S11) \ (L.S21 * src);
up   = R.S11 * down;
end
