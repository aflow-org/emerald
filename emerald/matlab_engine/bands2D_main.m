function [atl, field, G] = bands2D_main(energy, kx, epsilon_data, layers, fillingFactor, Lx, Lz, P, Q)

xsteps = length(kx);
periods=1;
steps = length(energy);
halfnpw = 2*max(P,Q)+1;
epsA_keys = string(cellfun(@(s) s.epsA, layers, 'UniformOutput', false));
epsB_keys = string(cellfun(@(s) s.epsB, layers, 'UniformOutput', false));
[epsA, epsB] = get_epsilon(epsilon_data, energy, epsA_keys, epsB_keys);
epsilon1 = epsB.z(:,1);
epsilon2 = epsB.z(:,2);
epsTrasf_1D = fourier1D_multi(epsilon1,epsilon2,fillingFactor,periods,Lz,halfnpw,4000);
epsTrasf = zeros(2*halfnpw+1,2*halfnpw+1,steps);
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
clear updateProgress   % <-- FIX position
% Preallocation
atl   = zeros(steps,xsteps);
field = zeros(steps,xsteps,N);

%% ===== INFO PARALLEL POOL =====
pool = gcp('nocreate');

if isempty(pool)
    fprintf('No parallel pool found. Starting default pool...\n');
    pool = parpool;  % use the default profile
end

fprintf('Parallel pool active:\n');
fprintf('- Workers: %d\n', pool.NumWorkers);
fprintf('- Type: %s\n', class(pool));
fprintf('- Cluster: %s\n', pool.Cluster.Profile);

%% ===== PROGRESS TRACKING =====
q = parallel.pool.DataQueue;

Ntot = xsteps;
printEvery = max(1, floor(Ntot/20));

afterEach(q, @(~) updateProgress(Ntot, printEvery));
fprintf('Start computation: 0/%d\n', Ntot);

%% ===== PARALLEL LOOP =====
tic
parfor j = 1:xsteps
    %disp(j)
    % avoid oversubscription
    maxNumCompThreads(1);

    atl_loc   = zeros(steps,1);
    field_loc = zeros(steps,N);
    for i = 1:steps
        myFunc = @(q,p) epsTrasf(Pn + p, Qn + q, i);
        epsconv = arrayfun(myFunc, Cq, Cp);

        en = energy(i);
        k0 = en*conv;

        matrix = matD(k0, Gx, Gz, kx(j), epsconv);

        [V,D] = eig(matrix);

        Ds = diag(D)*k0/Tz(2);
        [Ds2, index] = sort_vector(Ds);   % sort_vector.m (formerly ordina_vettore, not in the repo)

        Hyf = V(3*N+1:end,index);

        atl_loc(i)     = Ds2(1);
        field_loc(i,:) = Hyf;
    end

    atl(:,j)     = atl_loc;
    field(:,j,:) = field_loc;

    send(q,1);
end

fprintf('Completed: %d/%d\n', Ntot, Ntot);
toc
%% ===== progress function =====
function updateProgress(Ntot, printEvery)
    persistent count
    
    if isempty(count)
        count = 0;
    end
    
    count = count + 1;
    cn = mod(count,Ntot);
    if mod(count, printEvery) == 0 || count == Ntot
        fprintf('Progress: %d/%d (%.1f%%)\n', cn, Ntot, 100*count/Ntot);
        drawnow('limitrate');   % <-- VERY IMPORTANT on HPC
    end
end

end