function [W,V,Lambda] = layerMatrix(epsconv,Kx,mu)
    N = size(epsconv,1);
    Z = zeros(N);
    I = eye(N);
    P = [Z, mu*I-(Kx/epsconv)*Kx; -mu*I, Z];
    Q = [Z, epsconv-(Kx^2)/mu; -epsconv, Z];
    [W,Lambda2] = eig(P*Q);
    Lambda = sqrt(Lambda2);
    V = Q*W/Lambda;
end
