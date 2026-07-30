% Reconstruct the full matrix from struct with fields S11,S12,S21,S22
function M = joinMatrix4(A)
    M = [A.S11 A.S12; A.S21 A.S22];
end

