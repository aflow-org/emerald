function [x, z, Hy, Ex, Ez, Sz, er] = stackFieldsTM(Lambda, periods, materials, top_layers, ...
    interior_layers, bottom_layers, energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL)
%STACKFIELDSTM  TM (p) field maps Hy, Ex, Ez and normalised Sz in a 1D-periodic multilayer.
%
%   Same call signature and outputs as fields_tm.m, so it can be used as a
%   drop-in replacement from Python (Multilayer.fields).
%
%   Inputs
%     Lambda           grating period [m]
%     periods          number of repetitions of interior_layers
%     materials        struct from Python prepare_epsilon(materials, energy),
%                      already resolved at this single energy
%     *_layers         cell arrays of layer structs (thickness [nm], epsA, epsB, fg)
%     energy           photon energy [eV]
%     kpar             in-plane wavevector of the incident wave [1/m]
%     eps_in, eps_out  incidence and exit half-spaces
%     halfnpw          harmonics kept: -halfnpw..halfnpw
%     nx, nzTot        sampling points along x and (in total) along z
%     extL             thickness [nm] of the half-spaces shown in the maps
%
%   Outputs
%     x [1 x nx], z [1 x nz]  sampling coordinates [m]
%     Hy, Ex, Ez       complex fields [nx x nz]; Hy is returned as Z0*H/k0
%                      (k0 in 1/m), i.e. the same scaling as fields_tm.m
%     Sz               x-averaged Poynting flux / incident flux [1 x nz]
%     er               [real(epsz of material B); region thicknesses]
%
%   The x-component of epsilon enters through the inverse (Li) rule and epsz
%   through the direct (Laurent) rule, so hyperbolic layers are handled
%   correctly. See stackFieldsCore.m for conventions.

[x, z, Hy, Ex, Ez, Sz, er] = stackFieldsCore('TM', Lambda, periods, materials, top_layers, ...
    interior_layers, bottom_layers, energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL);

% The core works with Z0*H (same units as E); rescale Hy to the fields_tm.m convention.
Hy = Hy / (energy * 5067730.716156395);  % k0 = e/(hbar c) E, as stackFieldsCore
end
