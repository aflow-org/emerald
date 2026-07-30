function S = periodMultiplyer(Speriod, periods)
sz = size(Speriod,1)/2;
Z = zeros(sz);
I = eye(sz);
% Initialize SG and Sb matrix for compute the overall matrix for all
% periods
S = [Z I; I Z];
SB = Speriod; % Inizialize SB
% This converts period number in binary and store digits in a vector 
% for effective doubling algoritm e.g. 10 -> [1 0 1 0]
bindigits = dec2bin(periods) - '0';
lenbin = length(bindigits);

for i=lenbin:-1:1 % loop along binary digits in reversed order
    if bindigits(i) == 1 % Update S
        S = star2(S, SB);
    end
    if i > 1
        % Double SB for each digit except for the first one
        SB = star2(SB,SB);
    end
end
end
