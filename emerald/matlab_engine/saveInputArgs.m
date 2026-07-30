function saveInputArgs(varargin)
    % Get the calling function's name
    stack = dbstack('-completenames');
    callingFunction = stack(2).file;
    [~, functionName] = fileparts(callingFunction);

    % Get the number of input arguments
    numArgs = nargin;

    % Create a structure to store input arguments
    inputArgs = struct;

    % Loop through each input argument and store it in the structure
    for i = 1:numArgs
        argName = inputname(i);
        argValue = varargin{i};
        inputArgs.(argName) = argValue;
    end
    path = strcat('/Users/stefano/Documents/Ricerca/VPP/sistemi/matlab/args/', string(datetime('now','Format','HHmm_ss')));
    % Save the structure to a MAT file
    save (path, 'inputArgs');
end
