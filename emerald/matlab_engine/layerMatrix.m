function [W,V,Lambda] = layerMatrix(epsconv,Kx,mu,epszconv)
    % Eigenmodes of a layer (P*Q formulation, normalized Kx, Ky = 0).
    % epsconv  : convolution matrix of the in-plane permittivity (eps_x = eps_y)
    % epszconv : convolution matrix of eps_z (optional, default epsconv = isotropic).
    %            It enters P through Kx*inv(eps_z)*Kx, i.e. the TM (Ex) block:
    %            kz^2 = eps_x*(1 - kx^2/eps_z) for a homogeneous uniaxial layer.
    if nargin < 4 || isempty(epszconv)
        epszconv = epsconv;
    end
    N = size(epsconv,1);
    Z = zeros(N);
    I = eye(N);
    P = [Z, mu*I-(Kx/epszconv)*Kx; -mu*I, Z];
    Q = [Z, epsconv-(Kx^2)/mu; -epsconv, Z];
    [W,Lambda2] = eig(P*Q);
    Lambda = sqrt(Lambda2);
    V = Q*W/Lambda;
end
