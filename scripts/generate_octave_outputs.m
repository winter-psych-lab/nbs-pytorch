% Runs the ORIGINAL NBSglm.m / NBSstats.m / NBSview.m on the bundled
% SchizophreniaExample data and saves all outputs (observed test statistic,
% detected component adjacency matrix, summary text, and the NBSview.m
% network plot) into outputs-original/ in the repo root.
%
% Run from the original NBS1.2 directory so NBSglm.m/NBSstats.m/NBSview.m
% and the SchizophreniaExample data are on the path:
%
%   cd nbs-current/NITRC-multi-file-downloads/NBS1.2
%   nix-shell -p octave xvfb-run xwd imagemagick icewm \
%     --run "bash /path/to/run_generate_outputs.sh"
%
% (NBSview.m opens a figure window, which under headless Octave still
% needs a live X display to draw into even when only saving to a PNG
% file afterwards - see run_generate_outputs.sh for the Xvfb/icewm setup.)

outDir = '/home/jhowe/PycharmProjects/nbs-pytorch/outputs-original';
mkdir(outDir);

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
node_coor = dlmread(fullfile(exampleDir, 'COG.txt'));
node_label_raw = textread(fullfile(exampleDir, 'nodeLabels.txt'), '%s', 'delimiter', '\n');

GLM.y = y;
GLM.X = X;
GLM.contrast = [-1, 1];
GLM.test = 'ttest';
GLM.perms = 5000;

rand('twister', 42);
test_stat = NBSglm(GLM);

obs_mat = zeros(N, N);
obs_mat(ind_upper) = test_stat(1, :);
obs_mat = obs_mat + obs_mat';
dlmwrite(fullfile(outDir, 'observed_test_stat.txt'), obs_mat, 'delimiter', ' ', 'precision', 16);

STATS.thresh = 3.1;
STATS.alpha = 0.05;
STATS.N = N;
STATS.test_stat = test_stat;
STATS.size = 'Extent';

[n_cnt, con_mat, pval] = NBSstats(STATS, -1);

fid = fopen(fullfile(outDir, 'summary.txt'), 'wt');
fprintf(fid, 'Original NBS v1.2 (NBSglm.m + NBSstats.m, via GNU Octave %s)\n', version());
fprintf(fid, 'Dataset: SchizophreniaExample (N=%d nodes, %d subjects)\n', N, nSubj);
fprintf(fid, 'test=ttest contrast=[-1,1] thresh=3.1 alpha=0.05 perms=%d size=Extent\n\n', GLM.perms);
fprintf(fid, 'n_cnt = %d\n', n_cnt);
for i = 1:n_cnt
    adj = full(con_mat{i});
    fprintf(fid, 'component %d: edges=%d pval=%.4f\n', i, sum(adj(:)), pval(i));
    dlmwrite(fullfile(outDir, sprintf('component_%d_adjacency.txt', i)), adj, 'delimiter', ' ', 'precision', 1);
end
if n_cnt == 0
    fprintf(fid, 'No significant components\n');
end
fclose(fid);
type(fullfile(outDir, 'summary.txt'));

% --- NBSview.m: the original's own network plot ---
if n_cnt > 0
    nbs.n = n_cnt;
    nbs.con_mat = con_mat;
    nbs.node_coor = node_coor;
    nbs.node_label = node_label_raw;
    nbs.test_stat = obs_mat;
    nbs.pval = pval;

    graphics_toolkit('fltk');
    NBSview(nbs);
    drawnow();
    pause(2);
    print(gcf, fullfile(outDir, 'nbsview_network.png'), '-dpng', '-r150');
    fprintf('Saved %s\n', fullfile(outDir, 'nbsview_network.png'));
end

fprintf('All outputs written to %s\n', outDir);
