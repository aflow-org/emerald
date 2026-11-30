function [Stot, comp] = SMatrix(data, Lx, Lz, halfnpw, k0, kx)
% SMatrix computes the total scattering matrix for a multilayer structure.
%
% INPUTS:
%   data     : Array of structures (Nx1), where N is the number of layers.
%              Each structure must contain:
%                 - D     : Layer thickness
%                 - fg    : Horizontal filling factor of material A
%                 - epsA  : Dielectric function of material A 
%                 - epsB  : Dielectric function of material B 
%                   epsB and fg are optional, if not specified 
%                   is an omogenous layer of epsA
%                 - epszA, epszB : eps_z of A and B (optional, default
%                   epsA, epsB = isotropic); used for the TM block (layerMatrix)
%   Lx, Lz   : Periodicity of the structure along x and z directions
%   halfnpw  : Half of the number of Fourier harmonics retained in the expansion
%   k0       : Array of free-space wavenumbers (Mx1) eq. to M energy steps
%   kx       : Transverse wavevector component
%
% OUTPUT:
%   Stot     : Total scattering matrix, with dimensions (G x G x M),
%              where G = (2*halfnpw + 1)^2 
layers = size(data,2);
fourier_steps = 400;
steps = length(k0); % energy steps
mu = 1; % We assume not-magnetic materials
% energy_steps = max(size(data.epsA));
[Cp, Cq, ~,~, G, Wg, Vg] = precompute_indices(halfnpw,0, Lx, Lz, kx, k0(1));
% Tx = 2*[1; 0]*pi/Lx;
% Tz = 2*[0; 1]*pi/Lz;
% [Mp, Mq] = meshgrid(-P:P, -Q:Q);
% Pn = halfnpw+1;
% Qn = Pn;
% Vp = Mp(:);
% Vq = Mq(:);
% G=getG(Vp,Vq,Tx,Tz)
kxy = [kx 0];
Gx = G(:,1);

Kxv = kxy-Gx;
Kx = diag(Kxv(:,1));
comp.Kx=Kx;
N = size(Cp,1);
Z = zeros(N);
I = eye(N);
nb = 2*N;
S0 = repmat([zeros(nb) eye(nb); eye(nb) zeros(nb)],1,1,steps); 
Stot = S0; % Inizialize Stot
for i=1:layers
    el =  data(i);
    fg =  getf(el,'fg',1); % Horizontal filling factor
    if fg < 1
        % Compute Fourier transform if the layer is not homogenous
        epsTrasf_1D=fourier1D_multi(el.epsA,el.epsB,el.fg,1,Lx,2*halfnpw,fourier_steps);
        L = length(epsTrasf_1D);
        Lc = (L-1)/2+1;
        epsTrasf = zeros(L,L,steps);
        epsTrasf(:,Lc,:) = epsTrasf_1D.';
        epsconv = get_epsconv(epsTrasf, Cp, Cq);
        if isfield(el, 'epszA')
            % Same (Laurent) construction for eps_z
            epsTrasf_1Dz=fourier1D_multi(el.epszA,el.epszB,el.fg,1,Lx,2*halfnpw,fourier_steps);
            epsTrasf = zeros(L,L,steps);
            epsTrasf(:,Lc,:) = epsTrasf_1Dz.';
            epszconv = get_epsconv(epsTrasf, Cp, Cq);
        else
            epszconv = epsconv;
        end
    else 
        % Define directly convolution epsilon matrix if layer is homogenous
        epsconv = reshape(el.epsA,1,1,[]) .* I;
        if isfield(el, 'epszA')
            epszconv = reshape(el.epszA,1,1,[]) .* I;
        else
            epszconv = epsconv;
        end
    end
    SLayer = zeros(size(S0)); % Inizialize SLayer
    for j=1:length(k0)
        Kxn = Kx/k0(j);
        [W,V,Lamb] = layerMatrix(epsconv,Kxn,mu,epszconv);
        X = expm(-Lamb*k0(j)*el.D);
        A = W\Wg+V\Vg;
        B = W\Wg-V\Vg;
        D = X*B*(A\X);
        S11=(A-D*B)\(D*A-B);
        S12=((A-D*B)\X)*(A-(B/A)*B);
        S21=S12;
        S22=S11;
        SLayer(:,:,j) = [S11, S12; S21, S22];
    end
    Stot = star2(Stot,SLayer); % Update Stot
end
end