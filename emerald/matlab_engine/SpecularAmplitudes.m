function [rp0, rs0, Kxn0] = SpecularAmplitudes(Lambda, periods, materials, top_layers, interior_layers, bottom_layers, ...
    energy, kpar, eps_in, eps_out, halfnpw)
% Returns, for each energy point, the RAW complex specular (zero
% diffraction order) field-amplitude reflection coefficients for p and s
% polarization (rp0, rs0), plus the normalized in-plane wavevector
% Kxn0 = kx/k0 at that order. This is deliberately just the S-matrix
% linear algebra: no ellipsometry-specific interpretation (sign
% convention fix, rho/Psi/Delta, pseudo-dielectric-function inversion,
% non-grating guard, angle bookkeeping) happens here -- that
% post-processing lives in Python (Multilayer.ellipsometry in
% multilayer.py), since none of it needs the MATLAB engine.
%
% NOTE: as elsewhere in this codebase (RTA.m), tracing the S-matrix
% wiring in boundarySMatrix.m shows that the medium which physically
% acts as the incidence/ambient side (the "R" port that `source`/`Cin`/
% the reflected field are built from) is `eps_out`, and the exit/
% substrate side (the "T" port) is `eps_in` -- the opposite of what the
% parameter names suggest. This function does not correct for that; the
% Python side accounts for it when interpreting Kxn0/eps_out as ambient.

nm = 1e-9;
conversion_factor = 5067730.716;
layers = [top_layers repmat(interior_layers, 1, periods) bottom_layers];
thicknesses1 = cellfun(@(x) x.thickness, layers, 'UniformOutput', false);
thicknesses = double(cell2mat(thicknesses1));
epsA_keys = string(cellfun(@(s) s.epsA, layers, 'UniformOutput', false));
epsB_keys = string(cellfun(@(s) s.epsB, layers, 'UniformOutput', false));
f1 = cellfun(@(s) double(s.fg), layers, 'UniformOutput', false);
f = cell2mat(f1);

N = length(thicknesses);
points = length(energy);
k0 = energy * conversion_factor;
Lz = Lambda;

rp0 = zeros(points, 1);
rs0 = zeros(points, 1);
Kxn0 = zeros(points, 1);

% Same tiny artificial loss RTA.m uses to regularize matrix inversions
% near Rayleigh/Wood anomalies.
eps_reg = 1e-3;

for j = 1:points
    [epsxA, ~, epsxB, ~] = lookup_epsilon(materials, epsA_keys, epsB_keys, j);
    epsxA = conj(epsxA) - 1i*eps_reg;
    epsxB = conj(epsxB) - 1i*eps_reg;

    data = repmat(struct('D', 0, 'fg', 1, 'epsA', 1, 'epsB', 1), 1, N);
    for i = 1:N
        data(i).D = thicknesses(i) * nm;
        data(i).fg = f(i);
        data(i).epsA = epsxA(i);
        data(i).epsB = epsxB(i);
    end

    k0j = k0(j);
    kxj = kpar(j);
    if kxj == 0
        kxj = 1e-9 * k0j;
    end

    [Stot, comp] = SMatrix(data, Lambda, Lz, halfnpw, k0j, kxj);
    Kx0 = comp.Kx / k0j;
    STrB = boundarySMatrix(eps_in - 1i*eps_reg, Kx0, 'T');
    SRfB = boundarySMatrix(eps_out - 1i*eps_reg, Kx0, 'R');
    STr = joinMatrix4(STrB);
    SRf = joinMatrix4(SRfB);
    Wr = SRfB.W;

    SGlobal = star2(star2(SRf, Stot), STr);
    SG = splitMatrix4(SGlobal);

    Nh = 2*halfnpw + 1;
    delta = zeros(Nh, 1);
    delta(halfnpw+1) = 1;
    nt = size(SG.S11, 1);

    % Two coherent solves (p-source, s-source) reusing the same SGlobal
    % (SGlobal does not depend on polarization); keep only the specular
    % (zero) order of each.
    r0 = zeros(1,2);
    for s_idx = 1:2
        px = (s_idx==1); py = (s_idx==2);
        source = [px*delta; py*delta];
        Cin = Wr \ source;
        rt = Wr * SG.S11 * Cin;
        rx = rt(1:nt/2);
        ry = rt(nt/2+1:end);
        if s_idx == 1
            r0(s_idx) = rx(halfnpw+1);
        else
            r0(s_idx) = ry(halfnpw+1);
        end
    end
    rp0(j) = r0(1);
    rs0(j) = r0(2);
    Kxn0(j) = Kx0(halfnpw+1, halfnpw+1);
end
end
