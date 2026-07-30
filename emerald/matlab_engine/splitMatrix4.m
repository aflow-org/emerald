function S = splitMatrix4(M)
% Split matrix M into 4 blocks and return a struct.
% --- Validate input
if nargin ~= 1
    error('splitMatrix4:InvalidInput', 'Exactly one input matrix is required.');
end

if ~ismatrix(M)
    error('splitMatrix4:InvalidInput', 'Input must be a 2D matrix.');
end

rsplit = floor(size(M,1)/2);
csplit = floor(size(M,2)/2);

% Split matrix
S.S11 = M(1:rsplit,      1:csplit);
S.S12 = M(1:rsplit,      csplit+1:end);
S.S21 = M(rsplit+1:end,  1:csplit);
S.S22 = M(rsplit+1:end,  csplit+1:end);
end
