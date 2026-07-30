function [epsxA, epszA, epsxB, epszB] = lookup_epsilon(materials, epsA_keys, epsB_keys, j)
% Look up each layer's material epsilon at grid point j directly, with no interpolation:
%  materials (as produced by Python prepare_epsilon(materials_dict, energy)) is already
% resolved onto the exact energy grid used for the calling function's energy vector, so
% materials.(key).epsx(j)/epsz(j) already correspond to energy(j).

N = length(epsA_keys);
epsxA = zeros(1, N); epszA = zeros(1, N);
epsxB = zeros(1, N); epszB = zeros(1, N);
for i = 1:N
    ma = materials.(epsA_keys(i));
    epsxA(i) = ma.epsx(j);
    epszA(i) = ma.epsz(j);
    if epsB_keys(i) == ""
        epsxB(i) = epsxA(i);
        epszB(i) = epszA(i);
    else
        mb = materials.(epsB_keys(i));
        epsxB(i) = mb.epsx(j);
        epszB(i) = mb.epsz(j);
    end
end
end
