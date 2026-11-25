%% RUN_DATASETS  Collocation datasets (Simulink) and noisy-label copies.
%  dataset_alpha5.mat and dataset_alpha10.mat are provided in data/; alpha = 1 and 2 are generated
%  here with the same episode design (about 1-2 h each). Existing files are skipped.
addpath(fileparts(fileparts(mfilename('fullpath')))); P = cpinn_setup();
for a = [1 2 5 10]
    f = fullfile(P.data, sprintf('dataset_alpha%d.mat', a));
    if ~isfile(f), gen_dataset(a, f, struct('N_colloc',500)); end
end
for mV = [1 5 10]
    f = fullfile(P.data, sprintf('dataset_alpha5_noise%dmV.mat', mV));
    if ~isfile(f), make_noisy_dataset(fullfile(P.data,'dataset_alpha5.mat'), f, mV*1e-3, 2026); end
end
