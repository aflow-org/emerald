function [R, T, A, signs, SGlobal] = RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers, ...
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
if nargin < 12 || isempty(pol)
    pol = 'TM';
end

% save('~/sim/emerald/dati/01.mat')
nm = 1e-9;
conversion_factor = 5067730.716; 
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

% Tiny artificial loss used only to regularize the matrix inversions in
% SMatrix/boundarySMatrix near Rayleigh/Wood anomalies
eps_reg = 1e-3;

for j = 1:points
    [epsxA, ~, epsxB, ~] = lookup_epsilon(materials, epsA_keys, epsB_keys, j);
    % The mode solver (layerMatrix.m, via its Lambda=sqrt(...) branch choice)
    % implicitly assumes the opposite sign convention for absorption
    epsxA = conj(epsxA) - 1i*eps_reg;
    epsxB = conj(epsxB) - 1i*eps_reg;
    [~, ~, ~, epszB_int] = lookup_epsilon(materials, epsAint_keys, epsBint_keys, j);
    signs(j) = (prod(real(epszB_int)) > 0)*2 - 1;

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
        % A negligible offset lifts the degeneracy without affecting physics.
        kxj = 1e-9 * k0j;
    end

    [Stot, comp] = SMatrix(data, Lambda, Lz, halfnpw, k0j, kxj);
    Kxn0 = comp.Kx / k0j;
    STrB = boundarySMatrix(eps_in - 1i*eps_reg, Kxn0, 'T');
    SRfB = boundarySMatrix(eps_out - 1i*eps_reg, Kxn0, 'R');
    STr = joinMatrix4(STrB);
    SRf = joinMatrix4(SRfB);
    Wr = SRfB.W;
    Wt = STrB.W;

    SGlobal = star2(star2(SRf, Stot), STr);
    SG = splitMatrix4(SGlobal);

    Nh = 2*halfnpw + 1;
    delta = zeros(Nh, 1);
    delta(halfnpw+1) = 1;

    nt = size(SG.S11, 1);
    I = eye(nt/2);

    % comp.Kx == diag(kx - Gx).
    Kxn = Kxn0;
    Kzr = -sqrt(eps_out*I - Kxn.^2).';
    Kzt = sqrt(eps_in*I - Kxn.^2);

    % Solve once per polarization state requested
    [pol_list, weights] = resolve_polarization(pol);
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

        Rj = Rj + weights(s) * sum(real(-Kzr) * rq);
        Tj = Tj + weights(s) * sum(real(Kzt) * tq);
    end

    R(j) = Rj;
    T(j) = Tj;
    if N > 0
        A(j, end) = 1 - R(j) - T(j);
    end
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
