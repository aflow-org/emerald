% GENERATE_REFERENCES  Run the current MATLAB engine on every case in tests/inputs
% and save the outputs to tests/reference/<name>.mat.
%
% Each reference file contains:
%   out      struct with one field per output (names from the input case outnames)
%   elapsed  run time [s] (median of nrep runs for system cases): baseline for
%            comparing the speed of the Python port
%   meta     MATLAB version, platform, date, number of threads
%
% Run build_inputs.m first. The engine version used (git commit + SHA-256 of the
% .m files) is recorded separately in tests/reference/engine_manifest.txt.

here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));
indir  = fullfile(root, 'tests', 'inputs');
outdir = fullfile(root, 'tests', 'reference');
if ~exist(outdir, 'dir'); mkdir(outdir); end
addpath(fullfile(root, 'emerald', 'matlab_engine'));

meta = struct('matlab', version, 'platform', computer, 'date', char(datetime('now')), ...
    'threads', maxNumCompThreads);
nrep = 3;
files = dir(fullfile(indir, '*.mat'));
fprintf('%-34s %-20s %10s  %s\n', 'case', 'function', 'time [s]', 'status');
for i = 1:numel(files)
    c = load(fullfile(indir, files(i).name));
    no = numel(c.outnames);
    res = cell(1, no);
    try
        reps = nrep; if strcmp(c.kind, 'unit'); reps = 1; end
        t = zeros(1, reps);
        for r = 1:reps
            tic; [res{:}] = feval(c.fn, c.args{:}); t(r) = toc;
        end
        out = cell2struct(res(:), c.outnames(:), 1); %#ok<NASGU>
        elapsed = median(t); %#ok<NASGU>
        save(fullfile(outdir, files(i).name), 'out', 'elapsed', 'meta', '-v7');
        status = 'ok';
        elapsedv = median(t);
    catch err
        status = ['ERROR: ' err.message];
        elapsedv = NaN;
    end
    fprintf('%-34s %-20s %10.4f  %s\n', c.name, c.fn, elapsedv, status);
end
