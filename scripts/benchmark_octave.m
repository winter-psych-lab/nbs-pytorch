% Benchmark: original NBSglm.m / NBSstats.m on the SchizophreniaExample
% dataset, run headlessly under GNU Octave (no MATLAB available on this
% machine). Mirrors scripts/generate_octave_reference.m's setup exactly,
% but times the compute instead of comparing results.
%
% Run from the NBS1.2 directory:
%   cd nbs-current/NITRC-multi-file-downloads/NBS1.2
%   nix-shell -p octave --run "octave --no-gui --eval \"run('<repo>/scripts/benchmark_octave.m')\""

exampleDir = 'SchizophreniaExample';
matDir = fullfile(exampleDir, 'matrices');

files = dir(fullfile(matDir, 'subject*.txt'));
names = sort({files.name});
nSubj = numel(names);
tmp = dlmread(fullfile(matDir, names{1}));
N = size(tmp, 1);

C = zeros(N, N, nSubj);
for i = 1:nSubj
    C(:, :, i) = dlmread(fullfile(matDir, names{i}));
end

ind_upper = find(triu(ones(N, N), 1));
J = length(ind_upper);
y = zeros(nSubj, J);
for i = 1:nSubj
    m = C(:, :, i);
    y(i, :) = m(ind_upper)';
end

X = dlmread(fullfile(exampleDir, 'designMatrix.txt'));

GLM.y = y;
GLM.X = X;
GLM.contrast = [-1, 1];
GLM.test = 'ttest';
GLM.perms = 5000;

rand('twister', 42);
t0 = tic;
test_stat = NBSglm(GLM);
t_glm = toc(t0);
fprintf('NBSglm (perms=%d, N=%d, J=%d): %.3f s\n', GLM.perms, N, J, t_glm);

STATS.thresh = 3.1;
STATS.alpha = 0.05;
STATS.N = N;
STATS.test_stat = test_stat;
STATS.size = 'Extent';

t0 = tic;
[n_cnt, con_mat, pval] = NBSstats(STATS, -1);
t_stats = toc(t0);
fprintf('NBSstats: %.3f s\n', t_stats);
fprintf('TOTAL (NBSglm + NBSstats): %.3f s\n', t_glm + t_stats);
fprintf('n_cnt=%d\n', n_cnt);
