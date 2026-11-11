% Headless comparison run: calls the ORIGINAL NBSglm.m / NBSstats.m
% directly (no GUI, no NBSrun.m file-path magic) on the bundled
% SchizophreniaExample data, with the same parameters used for the
% PyTorch reimplementation smoke test.
%
% Run from the original NBS1.2 directory so NBSglm.m/NBSstats.m and the
% SchizophreniaExample data are on the path, e.g.:
%
%   cd nbs-current/NITRC-multi-file-downloads/NBS1.2
%   nix-shell -p octave --run "octave --no-gui --eval \"run('<repo>/scripts/generate_octave_reference.m')\""
%
% Outputs octave_observed_test_stat.txt / octave_component_1.txt into the
% current directory; copy them into tests/fixtures/octave_reference/ to
% refresh the regression fixtures.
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
contrast = [-1, 1];

GLM.y = y;
GLM.X = X;
GLM.contrast = contrast;
GLM.test = 'ttest';

% --- 1) Observed statistic only (perms=0), for an exact numeric check ---
GLM.perms = 0;
test_stat_obs = NBSglm(GLM);
obs_mat = zeros(N, N);
obs_mat(ind_upper) = test_stat_obs(1, :);
obs_mat = obs_mat + obs_mat';
dlmwrite('octave_observed_test_stat.txt', obs_mat, 'delimiter', ' ', 'precision', 16);
fprintf('Saved observed test statistic matrix (N=%d, J=%d)\n', N, J);

% --- 2) Full permutation run, same thresh/alpha/perms as the Python side ---
GLM.perms = 5000;
rand('twister', 42);
test_stat = NBSglm(GLM);

STATS.thresh = 3.1;
STATS.alpha = 0.05;
STATS.N = N;
STATS.test_stat = test_stat;
STATS.size = 'Extent';

[n_cnt, con_mat, pval] = NBSstats(STATS, -1);

fprintf('n_cnt = %d\n', n_cnt);
for i = 1:n_cnt
    adj = full(con_mat{i});
    fprintf('component %d: edges=%d pval=%.4f\n', i, sum(adj(:)), pval(i));
    dlmwrite(sprintf('octave_component_%d.txt', i), adj, 'delimiter', ' ', 'precision', 1);
end
if n_cnt == 0
    fprintf('No significant components\n');
end
