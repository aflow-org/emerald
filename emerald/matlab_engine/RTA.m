function [R, T, A, signs, SGlobal] = RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers, ...
    energy, kpar, eps_in, eps_out, halfnpw)

save('~/sim/emerald/dati/01.mat')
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

for j = 1:points
    [epsxA, ~, epsxB, ~] = lookup_epsilon(materials, epsA_keys, epsB_keys, j);
    % The mode solver (layerMatrix.m, via its Lambda=sqrt(...) branch choice)
    % implicitly assumes the opposite sign convention for absorption than the
    % materials data (Im(eps)>0 = lossy, standard exp(-i*omega*t)/refractiveindex.info
    % convention). Left uncorrected, any absorptive material (metals, etc.)
    % gets R+T>1 (negative absorption) instead of R+T<1. Conjugating here
    % matches the solver's convention; verified against the analytic
    % Fresnel/Airy result for a lossy homogeneous slab.
    epsxA = conj(epsxA);
    epsxB = conj(epsxB);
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
        % Avoid exact normal incidence: at kx=0 the +/-order pairs share
        % identical |Kx|, so P*Q in layerMatrix.m has repeated eigenvalues
        % and eig() returns an ill-conditioned (sometimes singular)
        % eigenvector basis, which blows up R especially as halfnpw grows.
        % A negligible offset lifts the degeneracy without affecting physics.
        kxj = 1e-9 * k0j;
    end

    [Stot, comp] = SMatrix(data, Lambda, Lz, halfnpw, k0j, kxj);


    Kxn0 = comp.Kx / k0j;
    STrB = boundarySMatrix(eps_in, Kxn0, 'T');
    SRfB = boundarySMatrix(eps_out, Kxn0, 'R');
    STr = joinMatrix4(STrB);
    SRf = joinMatrix4(SRfB);
    Wr = SRfB.W;
    Wt = STrB.W;

    SGlobal = star2(star2(SRf, Stot), STr);
    SG = splitMatrix4(SGlobal);

    % TM polarization (px=1, py=0)
    px = 1; py = 0;
    Nh = 2*halfnpw + 1;
    delta = zeros(Nh, 1);
    delta(halfnpw+1) = 1;
    source = [px*delta; py*delta];
    Cin = Wr \ source;

    rt = Wr * SG.S11 * Cin;
    tt = Wt * SG.S21 * Cin;

    nt = size(SG.S11, 1);
    I = eye(nt/2);

    rx = rt(1:nt/2);
    ry = rt(nt/2+1:end);
    tx = tt(1:nt/2);
    ty = tt(nt/2+1:end);

    % comp.Kx == diag(kx - Gx).
    Kxn = Kxn0;
    Kzr = -sqrt(eps_out*I - Kxn.^2).';
    Kzt = sqrt(eps_in*I - Kxn.^2);
    rz = -Kzr\(Kxn*rx);
    tz = -Kzt\(Kxn*tx);

    rq = abs(rx).^2 + abs(ry).^2 + abs(rz).^2;
    tq = abs(tx).^2 + abs(ty).^2 + abs(tz).^2;
    RRj = real(-Kzr) * rq;
    TTj = real(Kzt) * tq;

    R(j) = sum(RRj);
    T(j) = sum(TTj);
    if N > 0
        A(j, end) = 1 - R(j) - T(j);
    end
end
end
