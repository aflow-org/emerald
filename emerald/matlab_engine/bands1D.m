%% Function
function res = bands1D(eps1,eps2,unit_cell,P,Q,relativePath)
arguments
    eps1 double
    eps2 double
    unit_cell struct
    P double
    Q double
    relativePath double
end
% Define constants
Lx = unit_cell.Lx;
Lz = unit_cell.Lz;
conv = 5067730;
halfnpw = max(P, Q)*2+1;
Tx = 2 * [1; 0] * pi / Lx;
Tz = 2 * [0; 1] * pi / Lz;
% Coordinate conversion
path = [Tx Tz]*relativePath.';
steps = size(path,2);
% Fourier transform of epsilon (dielectric function)
epsTrasf_1D = fourier1D(eps1, eps2, 0.5, 1, Lz, halfnpw, 4000);
epsTrasf = zeros(2 * halfnpw + 1, 2 * halfnpw + 1);
epsTrasf(halfnpw + 1, :) = epsTrasf_1D;
%%

Pn = halfnpw + 1;
Qn = halfnpw + 1;

% Convolution matrix
[Mp, Mq] = meshgrid(-P:P, -Q:Q);
Vp = Mp(:);
Vq = Mq(:);
N = length(Vp);
Bp = repmat(Vp, 1, N);
Bq = repmat(Vq, 1, N);
Cp = Bp - Bp';
Cq = Bq - Bq';

% Construct 2D convolution matrix for epsilon
M = zeros(N, N, 2);
M(:, :, 1) = Cp;
M(:, :, 2) = Cq;

% Function to access epsilon Fourier coefficients
myFunc = @(x1, x2) epsTrasf(Pn + x1, Qn + x2);
epsconv = arrayfun(myFunc, Cp, Cq);
epsconv2 = blkdiag(epsconv,epsconv,epsconv);
% Reciprocal lattice vectors
G = getG(Vp, Vq, Tx, Tz);
Zn = zeros(N);
% Initialize energy matrix for band structure
energy = zeros(steps, N*3);

% Loop over beta vectors (kx, kz grid)
count = 0;
lastperc = -1;
q = parallel.pool.DataQueue;
afterEach(q, @(~) update(steps));
%%
for j = 1:steps
    send(q,1);
    beta = path(:,j).';
    K = G + beta;
    Kx = diag(K(:,1));
    Kz = diag(K(:,2));
    Kb = [Zn -Kz Zn; Kz Zn -Kx; Zn  Kx Zn];
    Kq = Kb^2;

    % Solve eigenvalue problem for each (kx, kz)
    [V, D] = eig(Kq, epsconv2);
    val = sqrt(-diag(D)) / conv;
    val(real(val) < 1e-3) = 0;
    energy(j, :) = real(val);
end
en = sort(energy,2);
Z = sort(en(round(steps/3), :));
pbn = find(Z>0,1);
res.energy = en;
res.pbn = pbn;
    function update(points)
    count = count + 1;
    perc = floor(100 * count / points);

    if mod(perc,10) == 0 && perc ~= lastperc
        disp([num2str(perc) '%'])
        lastperc = perc;

    end

end
end
