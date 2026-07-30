function result = star2(SA, SB)
%  Vectorized Redheffer star product for scattering matrices in multi
%  enery tensor form.
%
%   SA, SB : 3D arrays of size [N N nSteps], each representing a scattering
%            matrix of size N x N for each energy step.
%
%   result : 3D array of size [N N nSteps], result of star product.
%
%   Assumes both SA and SB can be partitioned as 2x2 block matrices
%   with equal block sizes (N even).

    [N, M, nSteps] = size(SA);
    if N ~= M, error('SA must be square'); end
    if ~isequal(size(SA), size(SB))
        error('SA and SB must be the same size');
    end
    n = N/2;

    % Extract block matrices
    S11A = SA(1:n, 1:n, :);   S12A = SA(1:n, n+1:end, :);
    S21A = SA(n+1:end, 1:n, :); S22A = SA(n+1:end, n+1:end, :);

    S11B = SB(1:n, 1:n, :);   S12B = SB(1:n, n+1:end, :);
    S21B = SB(n+1:end, 1:n, :); S22B = SB(n+1:end, n+1:end, :);

    % Identity replicated across pages
    I = repmat(eye(n), 1, 1, nSteps);

    % Compute inverses for all energy steps at once
    F = pageinv(I - pagemtimes(S11B, S22A));
    G = pageinv(I - pagemtimes(S22A, S11B));

    % Star product blocks
    S11 = S11A + pagemtimes(pagemtimes(S12A, F), pagemtimes(S11B, S21A));
    S12 = pagemtimes(pagemtimes(S12A, F), S12B);
    S21 = pagemtimes(pagemtimes(S21B, G), S21A);
    S22 = S22B + pagemtimes(pagemtimes(S21B, G), pagemtimes(S22A, S12B));

    % Assemble into the full scattering matrix
    result = [S11, S12; S21, S22];
end
