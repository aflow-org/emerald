function epsconv = get_epsconv(epsTrasf, Cp, Cq)
    % Build convolution matrix given precomputed indices matrix Cp and Cq
    % INPUT epsTrasf: (2N+1)x(2N+1)x M where M is number of energy steps
    % Cp and Cq matrix with convolution index
    steps = size(epsTrasf, 3); % energy steps
    C = size(epsTrasf, 1);
    Cn = (C-1)/2+1;
    idx = sub2ind(size(epsTrasf), Cn + Cp, Cn + Cq);
    epsconv = epsTrasf(idx);
end
