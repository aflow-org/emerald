%clear
clc
load(('~/sim/emerald/dati/01.mat'));
halfnpw =4;
periods =4;
energy=1.045113;
[R, T, A, signs, SG] = RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers, ...
    energy, kpar, eps_in, eps_out, halfnpw);
disp(R)
%sg0=SG
%%
a
%%
N = 2;
mu = 1;
Lx=1e-6;
energy = 1.1;
k0 = energy*5067730;
Kxd = [-N:N]*2*pi/Lx;
Kx = diag(Kxd)/k0;
epsconv = 4*eye(2*N+1);
[W,V,Lambda] = layerMatrix(epsconv,Kx,mu);
W
%%
[Cp, Cq, ~,~, G, Wg, Vg] = precompute_indices(3,0, 1e-7, 1e-7, 0);
G
%%
clear
load('~/sim/emerald/dati/01.mat')

[R, T, A, signs, SGlobal] = RTA(Lambda, periods, materials, top_layers, interior_layers, bottom_layers, ...
    energy, kpar, eps_in, eps_out, halfnpw);

