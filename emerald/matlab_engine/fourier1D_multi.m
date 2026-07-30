function result=fourier1D_multi(eps1,eps2,f,periods,Lambda,halfnpw,steps_fourier)
% Photonic crystal parameters
N = periods;           % Number of periods
P = halfnpw;
% Period length (e.g. 1 length unit)
dutyCycle = f*100;   % Duty cycle in percent
k = 2 * pi / Lambda;  % Wavenumber (e.g. k = 2*pi/Lambda)
nl = N*Lambda;
steps = size(eps1,1);
result = zeros(steps,2*P+1);
% Build the spatial vector (x) for N periods
x = linspace(0, nl, steps_fourier);  % Spatial vector
Z = zeros(1, 2*P+1);  % From n=0 to n=N (so N+1 values)
epsilon_square = square(2*pi*x/Lambda, dutyCycle);
for n=1:steps
    % Map the square wave values onto high and low epsilon
    epsilon = eps1(n) + (eps2(n) - eps1(n))*(epsilon_square + 1)/2;
    % Preallocate a vector for the integral results for each n
    integral_values = Z;
    % Loop over n from -P to P
    for p = -P:P
        exponential_term = exp(1i * double(k) * double(p) * double(x));
        product_function = epsilon .* exponential_term;
        integral_value = trapz(x, product_function);
        % Store the integral value in the vector
        integral_values(P+p+1) = integral_value;
    end
    row_result = integral_values.'/nl;
    result(n,:) = row_result;
end
