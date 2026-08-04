function [Cp, Cq, Pn, Qn, G, Wg, Vg] = precompute_indices(P, Q, Lx, Lz, kx)
    if nargin < 5
        kx = 0;
    end
    % Precompute index differences for convolution matrices
    [Mp, Mq] = meshgrid(-P:P, -Q:Q);
    Vp = Mp(:);
    Vq = Mq(:);
    Cp = Vp - Vp.';  
    Cq = Vq - Vq.';  
    %%
    N = length(Vp);
    I = eye(N);
    Bp = repmat(Vp,1,N);
    Bq = repmat(Vq,1,N);
    Cp = Bp - Bp';
    Cq = Bq - Bq';
    %%
    Tx = 2*[1; 0]*pi/Lx;
    Tz = 2*[0; 1]*pi/Lz;
    G=getG(Vp,Vq,Tx,Tz);
    % center indices for Fourier coefficients
    Pn = P + 1;
    Qn = Q + 1;
    % Compute gap space W and V
    epsconv = eye(size(Cp));
    Kxv = kx - G(:,1);
    % NOTE: at kx==0, symmetric +/-p harmonic pairs share identical |Kx|,
    % so Kx has repeated |value| pairs and P*Q in layerMatrix.m has
    % clustered-degenerate eigenvalues; eig() can then return an
    % ill-conditioned eigenvector basis for Wg,Vg (used as the common
    % reference for every internal layer's S-matrix), which can silently
    % corrupt R/T especially as halfnpw grows. Callers should pass a
    % kx already offset away from exact 0 (see RTA.m) to avoid this.
    Kx = diag(Kxv);
    [Wg,Vg,~] = layerMatrix(epsconv,Kx,1);
end
