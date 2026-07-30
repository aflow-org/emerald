function [epsA, epsB] = get_epsilon(data, energy, epsA_keys, epsB_keys)
% data: structure corresponding to the dictionary given by the
% Python function load_layers in multilayer.py
% energy: vector (1xM) with the energies for which the
% dielectric functions must be computed
% epsA_keys, epsB_keys: vectors (1xN) where N is the number of layers the
% structure is composed of, with the keys identifying the material in
% data
% OUTPUT:   epsx, epsz: matrices (MxN) with the epsilon values corresponding to
% the specified energies

energy = energy(:); % Ensure that is a column vector
epsA = interpolate_epsilon(energy, epsA_keys, data);
epsB = interpolate_epsilon(energy, epsB_keys, data);
end

%%
function eps = interpolate_epsilon(energy, keys, data)
    N = length(keys);
    M = length(energy);
    B = ones(M, N);
    eps.x = B; % Initialize the output matrix for epsilon values
    eps.z = B;
    for i = 1:N % Loop over layers
        material_key = keys(i);
        if material_key ~= '0'
            eps_structure = data.(material_key);
            if eps_structure.type == 1 && M > 1
                eps.x(:, i) = interpol(eps_structure.epsx, eps_structure.energy, energy);
                eps.z(:, i) = interpol(eps_structure.epsz, eps_structure.energy, energy);
            elseif eps_structure.type == 1
            % if M is only one
               [~, minIndex] = min(abs(energy-eps_structure.energy));
                eps.x(:, i) = eps_structure.epsx(minIndex);
                eps.z(:, i) = eps_structure.epsz(minIndex);
            else
                eps.x(:, i) = eps_structure.epsx(1);
                eps.z(:, i) = eps_structure.epsz(1);
            end
        end
    end
end

function res = ensureMat(x)
    if iscell(x)
        res = cell2mat(x);
    else
        res = x;
    end
end
function res = d2m(x)
    res = double(ensureMat(x));
end

function res = interpol(epsilon, energy, energy_new)
% energy      : Mx1 original energies
% epsilon     : Mx1 epsilon values
% energy_new  : Nx1 energies to interpolate on
%
% res : Nx1 interpolated epsilon

    res = interp1(energy(:), epsilon(:), energy_new(:), ...
        'linear',  'extrap');
end
