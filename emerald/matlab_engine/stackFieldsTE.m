function [x, z, Ey, Hx, Hz, Sz, er] = stackFieldsTE(Lambda, periods, materials, top_layers, ...
    interior_layers, bottom_layers, energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL)
%STACKFIELDSTE  TE (s) field maps Ey, Hx, Hz and normalised Sz in a 1D-periodic multilayer.
%
%   Same call signature as stackFieldsTM.m / fields_tm.m; the three field
%   outputs are the TE triplet instead of the TM one.
%
%   Outputs
%     x [1 x nx], z [1 x nz]  sampling coordinates [m]
%     Ey, Hx, Hz       complex fields [nx x nz]; Hx, Hz are returned as Z0*H/k0
%                      (k0 in 1/m), the same scaling as Hy in fields_tm.m
%     Sz               x-averaged Poynting flux / incident flux [1 x nz]
%     er               [real(epsx of material B); region thicknesses]
%
%   For a uniaxial medium with the optic axis along z, a TE wave only feels
%   the in-plane component (eps_yy = epsx), so epsz is not used here. The
%   incident wave has Ey = 1 with zero phase at x = 0 on the first physical
%   interface. See stackFieldsCore.m for conventions.

[x, z, Ey, Hx, Hz, Sz, er] = stackFieldsCore('TE', Lambda, periods, materials, top_layers, ...
    interior_layers, bottom_layers, energy, kpar, eps_in, eps_out, halfnpw, nx, nzTot, extL);

% The core works with Z0*H (same units as E); rescale to the fields_tm.m convention.
k0 = energy * 5067730.716156395;  % e/(hbar c), as stackFieldsCore
Hx = Hx / k0;
Hz = Hz / k0;
end
