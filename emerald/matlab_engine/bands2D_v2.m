function [atl, field, G] = bands2D_v2(energy_start,energy_end,epsilon, kx, fillingFactor, Lx, Lz, P, Q, halfnpw)
save("dati/b4.mat")
xsteps = length(kx);
periods=1;
npoints =  size(epsilon, 1);
energy = epsilon(energy_start:energy_end,1);
steps=energy_end-energy_start+1;
epsTrasf_1D=fourier1D_multi(epsilon(:,2),epsilon(:,3),fillingFactor,periods,Lz,halfnpw,4000);
epsTrasf = zeros(2*halfnpw+1,2*halfnpw+1,npoints);
epsTrasf(halfnpw+1,:,:) = epsTrasf_1D.';
Tx = 2*[1; 0]*pi/Lx;
Tz = 2*[0; 1]*pi/Lz;
conv=5067730;
% Convolution matrix
[Mp, Mq] = meshgrid(-P:P, -Q:Q);
Pn = halfnpw+1;
Qn = Pn;
Vp = Mp(:);
Vq = Mq(:);
N = length(Vp);
I = eye(N);
Bp = repmat(Vp,1,N);
Bq = repmat(Vq,1,N);
Cp = Bp - Bp';
Cq = Bq - Bq';
M = zeros(N,N,2);
M(:,:,1) = Cp;
M(:,:,2) = Cq;
G = getG(Vp,Vq,Tx,Tz);
Gx = G(:,1);
Gz = G(:,2);
res = zeros(steps,N*2);
atl = zeros(steps,xsteps);
field = zeros(steps,xsteps, N);

%% Main loop
for j=1:xsteps
    fprintf('%f/%f\n', j, xsteps)
    for i=1:steps
        myFunc = @(q,p) epsTrasf(Pn + p,Qn + q,i);
        epsconv = arrayfun(myFunc, Cq, Cp);
        en = energy(i);
        k0 = en*conv;
        matrix=matD(k0,Gx,Gz,kx(j),epsconv);
        [V,D] = eig(matrix);
        Ds = diag(D)*k0/Tz(2);
        [Ds2, index] = sort_vector(Ds);
        Hyf = V(3*N+1:end,index);
        Dn=diag(D)*k0/Tz(2);
        res(i,:) = Ds2.';
        atl(i,j) = res(i,1);
        field(i,j,:) = Hyf;
    end
end
end
