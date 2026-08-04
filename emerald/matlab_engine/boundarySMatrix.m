function S = boundarySMatrix(epsilon,Kxn,mode)
    mu = 1;
    I = eye(size(Kxn,1));
    epsconv = I * epsilon;
    % Vacuum/gap reference W0,V0 MUST use the same Kx as Wg,Vg (precompute_indices.m),
    % since both are stitched together via star2 in the same S-matrix chain (RTA.m).
    % Using Kx=0 here (as before) while Wg,Vg use kx-Gx made the two references
    % inconsistent for every non-zero diffraction order, corrupting R/T as soon as
    % halfnpw>=1 (confirmed: with matched eps_in=eps_out=eps_layer, R should be
    % exactly 0 for any halfnpw, but was 1 for halfnpw>=1 before this fix).
    [W0,V0,~] = layerMatrix(I,Kxn,1); % Compute the vacuum W0, V0 at the SAME Kx
    [W,V,~] = layerMatrix(epsconv,Kxn,mu); % Compute the external layers W and V
    A = W0\W+V0\V;
    B = W0\W-V0\V;
    S.W = W;
    I = eye(size(A));
    if mode == 'R'
        S.S11 = -A\B;
        S.S12 = 2*I/A;
        S.S21 = (A-B/A*B)/2;
        S.S22 = B/A;
    end
    if mode == 'T'
        S.S22 = -A\B;
        S.S21 = 2*I/A;
        S.S12 = (A-B/A*B)/2;
        S.S11 = B/A;
    end
end
