function result=fourier1D(eps1,eps2,f,periods,Lambda,halfnpw,steps)
% Photonic crystal parameters
N = periods;           % Number of periods
P = halfnpw;
% Period length (e.g. 1 length unit)
dutyCycle = f*100;   % Duty cycle in percent
epsilon_high = eps2; % Permittivity of the high-epsilon material
epsilon_low = eps1;   % Permittivity of the low-epsilon material
steps_fourier = steps;
k = 2 * pi / Lambda;  % Wavenumber (e.g. k = 2*pi/Lambda)
nl = N*Lambda;
% Build the spatial vector (x) for N periods
x = linspace(0, nl, steps_fourier);  % Spatial vector

% Build the square wave for epsilon with N periods and the given duty cycle
epsilon_square = square(2*pi*x/Lambda, dutyCycle);

% Map the square wave values onto high and low epsilon
epsilon = epsilon_low + (epsilon_high - epsilon_low)*(epsilon_square + 1)/2;



% Preallocate a vector for the integral results for each n
integral_values = zeros(1, 2*P+1);  % From n=0 to n=N (so N+1 values)

% Loop over n from -P to P
for p = -P:P
    % Exponential term e^(ikxn) for each n
    exponential_term = exp(1i * k * p * x);

    % Multiply the square wave (epsilon) by e^(ikxn)
    product_function = epsilon .* exponential_term;

    % Numerical integration using the trapezoidal method
    integral_value = trapz(x, product_function);

    % Store the integral value in the vector
    integral_values(P+p+1) = integral_value;  % +1 because MATLAB indices start at 1
end
result = integral_values.'/nl;
if dutyCycle == 50
   % result = result - result(3);
end
end
