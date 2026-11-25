%% RUN_EVALUATION  Evaluate every trained network on the scenarios of eval_cpinn (no training).
%  About 30-60 s per model. Writes to results/:
%    <model>_eval.mat, <model>_eval_summary.csv   per model
%    summary_all.csv                              every model x scenario (RMSE in V)
%    summary_size_study.csv                       network size and seed study (RMSE in mV)
addpath(fileparts(fileparts(mfilename('fullpath')))); P = cpinn_setup();
addpath(fileparts(mfilename('fullpath')));
J = model_list();
names = [{'a5_3x128_seed42'}, {J.name}]; names = unique(names, 'stable');
allS = table();
for k = 1:numel(names)
    mf = fullfile(P.models, [names{k} '.mat']);
    of = fullfile(P.results, [names{k} '_eval.mat']);
    if ~isfile(mf), fprintf(2,'model missing: %s\n', names{k}); continue; end
    if ~isfile(of)
        eval_cpinn(mf, struct('truth','analytic','label',names{k},'outFile',of));
    end
    E = load(of,'summary'); S = E.summary; S.TrainTime_h = nan(height(S),1);
    w = whos('-file', mf);
    if any(strcmp({w.name},'trainTime_s')), q = load(mf,'trainTime_s'); S.TrainTime_h(:) = q.trainTime_s/3600; end
    allS = [allS; S]; %#ok<AGROW>
end
writetable(allS, fullfile(P.results,'summary_all.csv'));

% network size and seed study
T = table();
for L = [2 3 4]
    for W = [32 64 128]
        for sd = [42 7 123]
            n = sprintf('a5_%dx%d_seed%d', L, W, sd);
            S = allS(allS.Model == n, :); if isempty(S), continue; end
            g = @(s) 1e3*S.RMSE_Ucell_mean(S.Scenario == s);
            T = [T; table(string(n), L, W, sd, g("S1"), g("S2"), g("S3"), g("S4"), g("S5"), g("CB"), ...
                S.CPU_s_mean(S.Scenario == "CB"), S.TrainTime_h(1), 'VariableNames', ...
                {'Model','Layers','Width','Seed','S1_inrange_mV','S2_manyshort_mV','S3_quasicont_mV', ...
                 'S4_OOD_mV','S5_direct_mV','CB_mV','CB_CPU_s','TrainTime_h'})]; %#ok<AGROW>
        end
    end
end
writetable(T, fullfile(P.results,'summary_size_study.csv'));
disp(T);
