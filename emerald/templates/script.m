% Remote band job (Multilayer.bands2D_remote): in.mat is written by bands2D_prepare.m with the
% variables file, energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q, jobid.
% The engine path below is the one of the HPC account: adapt it to where emerald/matlab_engine lives.
clear
addpath(genpath('~/m/matlab_engine'))
load('in.mat')
[atl, field, G] = bands2D_main(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q);
save('out.mat')
delete(gcp('nocreate'))
