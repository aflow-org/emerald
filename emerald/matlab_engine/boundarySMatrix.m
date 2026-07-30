function S = boundarySMatrix(epsilon,Kxn,mode)
    mu = 1;
    I = eye(size(Kxn,1));
    Z = zeros(size(Kxn,1));
    epsconv = I * epsilon;
    [W0,V0,~] = layerMatrix(I,Z,1); % Compute the vacuum W0, V0
    [W,V,~] = layerMatrix(epsconv,Kxn,mu); % Compute the external layers W and V
    A = W0\W+V0\V;
    B = W0\W-V0\V;
    S.W = W;
    if mode == 'R'
        S.S11 = -A\B;
        S.S12 = 2*inv(A);
        S.S21 = (A-B/A*B)/2;
        S.S22 = B/A;
    end
    if mode == 'T'
        S.S22 = -A\B;
        S.S21 = 2*inv(A);
        S.S12 = (A-B/A*B)/2;
        S.S11 = B/A;
    end
end
