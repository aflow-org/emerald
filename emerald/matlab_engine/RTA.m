function [R, T, A, signs, SGlobal, rAll] = RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers, ...
    energy, kpar, eps_in, eps_out, halfnpw, pol)

% pol selects the incident polarization state
% Accepted forms,
%   'TM' or 'p'            - TM/p polarization (px=1, py=0). Default.
%   'TE' or 's'             - TE/s polarization (px=0, py=1).
%   'unpolarized'/'avg'    - incoherent 50/50 average of TM and TE
%   numeric angle (degrees) - coherent linear polarization at that angle
%                             from the TM axis (0=TM, 90=TE), e.g. as set
%                             by a polarizer in an experiment.
%   2-element [px py]       - arbitrary (possibly complex) Jones vector,
%                             auto-normalized to unit total power.
%
% Additional output:
%   r0    - (points x numel(pol_list)) complex specular (zero-order)
%           reflection coefficient, projected onto the incident
%           polarization state used for each solve (see
%           resolve_polarization). This is the Fresnel-like complex
%           reflection coefficient r_{i,p}(omega, k_par) required by
%           the near-field radiative heat-flux formulas: |r0|.^2 for
%           propagating modes, Im(r0) for evanescent modes. For
%           'unpolarized'/'avg', column 1 is TM and column 2 is TE
%           (the two incoherent solves), not an averaged r.
%
%   rAll  - struct exposing the complex reflection coefficient at
%           EVERY diffraction order, not just the specular one:
%             rAll.rx, rAll.ry, rAll.rz  - (points x Nh x numel(pol_list))
%                 complex reflected field components per order, where
%                 Nh = 2*halfnpw+1 (order index n runs from -halfnpw to
%                 +halfnpw, stored at column halfnpw+1+n).
%             rAll.kx - (points x Nh) physical in-plane wavevector
%                 k_par + n*Gx of each order/energy point, same units
%                 as kpar, so an order can be matched to its actual
%                 momentum (needed because only the order whose kx
%                 equals the incident k_par, i.e. the specular order,
%                 is the r_{i,p}(omega, k_par) of the planar/Landauer
%                 theory; other orders are diffracted channels at a
%                 different k_par, physically meaningful only for a
%                 genuinely diffractive/periodic structure).
if nargin < 12 || isempty(pol)
    pol = 'TM';
end

% save('~/sim/emerald/dati/01.mat')
nm = 1e-9;
conversion_factor = 5067730.716156395;  % e/(hbar c) [1/m per eV], CODATA (= emerald/constants.py EV_TO_K0)
layers = [top_layers repmat(interior_layers, 1, periods) bottom_layers];
thicknesses1 = cellfun(@(x) x.thickness, layers, 'UniformOutput', false);
thicknesses = double(cell2mat(thicknesses1));
epsA_keys = string(cellfun(@(s) s.epsA, layers, 'UniformOutput', false));
epsB_keys = string(cellfun(@(s) s.epsB, layers, 'UniformOutput', false));
epsAint_keys = string(cellfun(@(s) s.epsA, interior_layers, 'UniformOutput', false));
epsBint_keys = string(cellfun(@(s) s.epsB, interior_layers, 'UniformOutput', false));
f1 = cellfun(@(s) double(s.fg), layers, 'UniformOutput', false);
f = cell2mat(f1);

N = length(thicknesses);
points = length(energy);
k0 = energy * conversion_factor;
Lz = Lambda;

R = zeros(points, 1);
T = zeros(points, 1);
A = zeros(points, max(N, 1));
signs = zeros(1, points);

% Resolved once: pol does not depend on the energy index j.
[pol_list, weights] = resolve_polarization(pol);
r0 = complex(nan(points, numel(pol_list)));

Nh = 2*halfnpw + 1;
rAll.rx = complex(nan(points, Nh, numel(pol_list)));
rAll.ry = complex(nan(points, Nh, numel(pol_list)));
rAll.rz = complex(nan(points, Nh, numel(pol_list)));
rAll.kx = nan(points, Nh);

% Tiny artificial loss used only to regularize the matrix inversions in
% SMatrix near Rayleigh/Wood anomalies (layers only, not the half spaces)
eps_reg = 1e-3;

for j = 1:points
    [epsxA, epszA, epsxB, epszB] = lookup_epsilon(materials, epsA_keys, epsB_keys, j);
    % The mode solver (layerMatrix.m, via its Lambda=sqrt(...) branch choice)
    % implicitly assumes the opposite sign convention for absorption
    epsxA = conj(epsxA) - 1i*eps_reg;
    epsxB = conj(epsxB) - 1i*eps_reg;
    epszA = conj(epszA) - 1i*eps_reg;
    epszB = conj(epszB) - 1i*eps_reg;
    [~, ~, ~, epszB_int] = lookup_epsilon(materials, epsAint_keys, epsBint_keys, j);
    signs(j) = (prod(real(epszB_int)) > 0)*2 - 1;

    data = repmat(struct('D', 0, 'fg', 1, 'epsA', 1, 'epsB', 1, 'epszA', 1, 'epszB', 1), 1, N);
    for i = 1:N
        data(i).D = thicknesses(i) * nm;
        data(i).fg = f(i);
        data(i).epsA = epsxA(i);
        data(i).epsB = epsxB(i);
        data(i).epszA = epszA(i);   % uniaxial layers: eps_z enters the TM block
        data(i).epszB = epszB(i);
    end

    k0j = k0(j);
    kxj = kpar(j);
    if kxj == 0
        % A negligible offset lifts the degeneracy without affecting physics.
        kxj = 1e-9 * k0j;
    end

    [Stot, comp] = SMatrix(data, Lambda, Lz, halfnpw, k0j, kxj);
    Kxn0 = comp.Kx / k0j;
    % Half spaces without eps_reg (2026-11-06): a lossy incidence medium made R wrong at
    % oblique incidence (1e-2 at 80 deg, R > 1 near grazing) against the lossless flux normalization.
    STrB = boundarySMatrix(eps_in, Kxn0, 'T');
    SRfB = boundarySMatrix(eps_out, Kxn0, 'R');
    STr = joinMatrix4(STrB);
    SRf = joinMatrix4(SRfB);
    Wr = SRfB.W;
    Wt = STrB.W;

    SGlobal = star2(star2(SRf, Stot), STr);
    SG = splitMatrix4(SGlobal);

    delta = zeros(Nh, 1);
    delta(halfnpw+1) = 1;

    nt = size(SG.S11, 1);
    I = eye(nt/2);

    % comp.Kx == diag(kx - Gx), i.e. the physical in-plane wavevector
    % of each diffraction order at this energy point.
    rAll.kx(j, :) = diag(comp.Kx).';
    Kxn = Kxn0;
    Kzr = -sqrt(eps_out*I - Kxn.^2).';
    Kzt = sqrt(eps_in*I - Kxn.^2);
    % specular order of the incident wave (normalized kx, kz in the incidence medium)
    kx_inc = Kxn(halfnpw+1, halfnpw+1);
    kz_inc = -Kzr(halfnpw+1, halfnpw+1);

    % Solve once per polarization state requested (pol_list/weights
    % resolved once outside the loop above)
    Rj = 0;
    Tj = 0;
    for s = 1:numel(pol_list)
        px = pol_list{s}(1);
        py = pol_list{s}(2);
        source = [px*delta; py*delta];
        Cin = Wr \ source;

        rt = Wr * SG.S11 * Cin;
        tt = Wt * SG.S21 * Cin;

        rx = rt(1:nt/2);
        ry = rt(nt/2+1:end);
        tx = tt(1:nt/2);
        ty = tt(nt/2+1:end);

        rz = -Kzr\(Kxn*rx);
        tz = -Kzt\(Kxn*tx);

        rq = abs(rx).^2 + abs(ry).^2 + abs(rz).^2;
        tq = abs(tx).^2 + abs(ty).^2 + abs(tz).^2;

        % Normalize by the incident power flux (R, T are power ratios at any angle;
        % NaN for an evanescent incident wave, which carries no flux).
        Pinc = incident_flux(px, py, kx_inc, kz_inc);
        if Pinc > 0
            Rj = Rj + weights(s) * sum(real(-Kzr) * rq) / Pinc;
            Tj = Tj + weights(s) * sum(real(Kzt) * tq) / Pinc;
        else
            Rj = NaN;
            Tj = NaN;
        end

        % Complex specular (zero-order) reflection coefficient,
        % projected onto the incident polarization state (px, py).
        % This is the Fresnel-like r_{i,p}(omega, k_par) required by
        % the near-field heat-flux formulas: |r|^2 for propagating
        % modes, Im(r) for evanescent modes.
        r0(j, s) = px*rx(halfnpw+1) + py*ry(halfnpw+1);

        % Full per-order complex reflection coefficients (all
        % diffraction orders, not projected/summed). Use rAll.kx(j,:)
        % to know which physical k_par each column corresponds to.
        rAll.rx(j, :, s) = rx.';
        rAll.ry(j, :, s) = ry.';
        rAll.rz(j, :, s) = rz.';
    end

    R(j) = Rj;
    T(j) = Tj;
    if N > 0
        A(j, end) = 1 - R(j) - T(j);
    end
end
end

function Pinc = incident_flux(px, py, kx_inc, kz_inc)
% z power flux of the incident wave, in the units of the reflected/transmitted sums.
% The source fixes the tangential field (Ex, Ey) = (px, py) of the incident wave; its
% full field has Ez = -kx*Ex/kz (TM part), so with the same Re(kz)*|E|^2 measure used
% for the scattered orders:
%   Pinc = Re(kz) * (|px|^2 * (1 + |kx|^2/|kz|^2) + |py|^2)
% (= eps/kz for TM, kz for TE, 1 at normal incidence; no TM/TE cross flux).
% It is 0 for an evanescent incident wave.
if real(kz_inc) <= 0
    Pinc = 0;
else
    Pinc = real(kz_inc) * (abs(px)^2 * (1 + abs(kx_inc)^2 / abs(kz_inc)^2) + abs(py)^2);
end
end

function [pol_list, weights] = resolve_polarization(pol)
if ischar(pol) || isstring(pol)
    key = lower(string(pol));
    switch key
        case {"tm", "p"}
            pol_list = {[1 0]};
            weights = 1;
        case {"te", "s"}
            pol_list = {[0 1]};
            weights = 1;
        case {"unpolarized", "unpol", "avg", "average"}
            % Incoherent 50/50 mix: no coherent cross term between TM and
            % TE, so this is a plain power average of two independent
            % solves (physically correct for an unpolarized source).
            pol_list = {[1 0], [0 1]};
            weights = [0.5 0.5];
        otherwise
            error('RTA:UnknownPolarization', ...
                ['Unrecognized polarization "%s". Use ''TM'', ''TE'', ' ...
                 '''unpolarized'', a numeric angle in degrees, or a ' ...
                 '2-element [px py] vector.'], pol);
    end
elseif isnumeric(pol) && isscalar(pol)
    % Coherent linear polarization at the given angle (degrees) from the
    % TM axis, e.g. matching a polarizer angle used in an experiment.
    theta = pol;
    pol_list = {[cosd(theta) sind(theta)]};
    weights = 1;
elseif isnumeric(pol) && numel(pol) == 2
    v = reshape(pol, 1, 2);
    nrm = sqrt(sum(abs(v).^2));
    if nrm == 0
        error('RTA:UnknownPolarization', 'Polarization vector [px py] cannot be zero.');
    end
    pol_list = {v / nrm};
    weights = 1;
else
    error('RTA:UnknownPolarization', 'Unsupported polarization specification.');
end
end
