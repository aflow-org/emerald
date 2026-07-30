function [result, index] = sort_vector(A)
    % Sort the second half (upper part) of matrix A
    % based on the real part of each column
    N = size(A,1);
    B = zeros(N/2, 1);
    [~, sorted_indices] = sort(real(A));
    sorted_column = A(sorted_indices);
    index = sorted_indices(N/2+1);
    result = sorted_column(N/2+1:end);
end
