%% RUN_TRAINING  Train every network of the study (see model_list.m).
%  Each model takes between about 5 h and 1.5 days on a laptop CPU. Finished models are skipped and
%  an interrupted training resumes from its checkpoint. Set GROUPS to train only part of the study:
%  'alpha', 'architecture', 'data', 'noresidual', 'size'.
addpath(fileparts(fileparts(mfilename('fullpath')))); P = cpinn_setup();
addpath(fileparts(mfilename('fullpath')));
if ~exist('GROUPS','var'), GROUPS = {'alpha','architecture','data','noresidual','size'}; end
J = model_list();
for k = 1:numel(J)
    if ~any(strcmp(GROUPS, J(k).group)), continue; end
    of = fullfile(P.models, [J(k).name '.mat']);
    if isfile(of), fprintf('%s exists, skipped\n', J(k).name); continue; end
    ds = fullfile(P.data, J(k).dataset);
    if ~isfile(ds), fprintf(2,'%s: dataset %s missing (run run_datasets)\n', J(k).name, J(k).dataset); continue; end
    o = J(k).opts; o.datasetFile = ds; o.outFile = of;
    fprintf('\n>>> [%s] %s\n', char(datetime('now','Format','HH:mm:ss')), J(k).name);
    train_cpinn(o);
end
