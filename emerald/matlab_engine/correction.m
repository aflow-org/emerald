function res = correction(x)
    % save('~/sim/emerald/dati/01b.mat')
    r = size(x,2);
    n = (r-1)/2;
    dp = [1:2:r];
    ix = imag(x);
    ix(dp) = 0;
    c = real(x-x(1));
    res=c+ix*1j;
end
