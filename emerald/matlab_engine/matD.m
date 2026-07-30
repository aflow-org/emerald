function M=matD(k0,Gx,Gz,betaX,epsconv)
    betaXn = betaX/k0;
    Gxn = diag(Gx/k0);
    Gzn = diag(Gz/k0);
    I = eye(size(Gzn));
    Z = zeros(size(Gzn));
    Kxn = betaXn*I-Gxn;
    C12 = I - (Kxn/epsconv)*Kxn;
    A = [Gzn Z; Z Gzn];
    B = [Z 1j*epsconv-Kxn^2;-1j*epsconv Z];
    C = [Z 1j*C12;-1j*I Z];
    M = [A C;B A];
end
