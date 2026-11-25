%% RUN_DRIFT_EXPERIMENTS  Adapting the trained main model (3x64, alpha = 5, seed 42) to an aged plant.
%
%  (A) fine-tuning with the residuals of the aged circuit (no labels)
%  (M) correction with noisy voltage labels of the aged plant while the residuals keep the
%      nominal parameters, with 5 % or 100 % of the episodes labelled, and the same labels
%      without the dynamic residuals (data + algebraic relation)
%  Every run starts from the trained main model (warm start). The reference is the exact solution
%  of the aged circuit; the gates keep the nominal time constants.
%  Stages, from the shortest to the longest run (restartable; set STAGES to run only some):
%    0 untouched model vs aged plants | 1-3 (A) with 25, 100, 100 Adam epochs + 300 L-BFGS
%    4-6 (M) 5 % labels, 100 % labels, 5 % labels without dynamic residuals
%  Output: results/drift/DRIFT_summary.csv
addpath(fileparts(fileparts(mfilename('fullpath')))); P = cpinn_setup();
if ~exist('STAGES','var'), STAGES = 0:6; end
resDir = fullfile(P.results,'drift'); if ~isfolder(resDir), mkdir(resDir); end
sigma = 5e-3; seed = 2026;
init = fullfile(P.models, 'a5_3x64_seed42.mat');
ds5  = fullfile(P.data, 'dataset_alpha5.mat');

plants = struct('name',{'D1','D2'}, 'p',{ ...
    struct('Rohm_ref',0.002275*1.15), ...                                              % ohmic +15 %
    struct('Rohm_ref',0.002275*1.15,'R1',0.001488*1.20,'R2',0.001319*1.20, ...         % + RC resistances +20 %,
           'C1',407.4*0.90,'C2',45.94*0.90)});                                         %   capacitances -10 %
base = struct('arch','structured','stateHidden',[64 64 64],'voltHidden',[64 64 64], ...
    'datasetFile',ds5,'initModelFile',init,'rngSeed',42,'learnRateAdam',1e-3);
budgets = {struct('numEpochsAdam',25, 'useLBFGS',false), ...
           struct('numEpochsAdam',100,'useLBFGS',false), ...
           struct('numEpochsAdam',100,'useLBFGS',true,'lbfgsMaxIter',300)};
bn = {'B1','B2','B3'};

jobs = struct('stage',{},'label',{},'plant',{},'opts',{});
for k = 1:numel(plants)
    jobs(end+1) = struct('stage',0,'label',['nominal_vs_' plants(k).name],'plant',k,'opts',[]); %#ok<SAGROW>
end
for b = 1:3
    for k = 1:numel(plants)
        o = merge(base, budgets{b}); o.physTrue = plants(k).p;
        lab = sprintf('FT_%s_%s', plants(k).name, bn{b});
        o.outFile = fullfile(P.models, ['a5_3x64_' lab '.mat']);
        jobs(end+1) = struct('stage',b,'label',lab,'plant',k,'opts',o); %#ok<SAGROW>
    end
end
dsM = @(frac) fullfile(P.data, sprintf('dataset_alpha5_D2_%gmV_lab%g.mat', sigma*1e3, 100*frac));
cfg = {4, 0.05, 1, 'LAB_D2_5pct_phys'; 5, 1.00, 1, 'LAB_D2_100pct_phys'; 6, 0.05, 0, 'LAB_D2_5pct_dataalg'};
for r = 1:size(cfg,1)
    o = merge(base, budgets{3}); o.datasetFile = dsM(cfg{r,2});
    o.lambda_phys = cfg{r,3}; o.lambda_alg = 1; o.lambda_data = 1;
    o.outFile = fullfile(P.models, ['a5_3x64_' cfg{r,4} '.mat']);
    jobs(end+1) = struct('stage',cfg{r,1},'label',cfg{r,4},'plant',2,'opts',o); %#ok<SAGROW>
end
if any(ismember(STAGES,[4 5 6]))
    for frac = [0.05 1.00]
        if ~isfile(dsM(frac)), make_mismatch_dataset(ds5, dsM(frac), plants(2).p, sigma, frac, seed); end
    end
end

for j = 1:numel(jobs)
    jb = jobs(j); if ~ismember(jb.stage, STAGES), continue; end
    of = fullfile(resDir, [jb.label '_eval.mat']); if isfile(of), continue; end
    mf = init;
    if ~isempty(jb.opts)
        mf = jb.opts.outFile;
        if ~isfile(mf)
            fprintf('\n>>> [%s] stage %d  %s\n', char(datetime('now','Format','HH:mm:ss')), jb.stage, jb.label);
            train_cpinn(jb.opts);
        end
    end
    eval_cpinn(mf, struct('truth','analytic','label',jb.label,'outFile',of, ...
        'physTrue',plants(jb.plant).p,'scenarios',{{'S1','S2','S3','S4','CB'}}));
end

T = table();
for j = 1:numel(jobs)
    of = fullfile(resDir, [jobs(j).label '_eval.mat']); if ~isfile(of), continue; end
    E = load(of,'summary'); S = E.summary; g = @(s) 1e3*S.RMSE_Ucell_mean(S.Scenario == s);
    tt = NaN;
    if ~isempty(jobs(j).opts) && isfile(jobs(j).opts.outFile)
        q = load(jobs(j).opts.outFile,'trainTime_s'); tt = q.trainTime_s/60;
    end
    T = [T; table(string(jobs(j).label), string(plants(jobs(j).plant).name), jobs(j).stage, ...
        g("S1"), g("S2"), g("S3"), g("S4"), g("CB"), tt, 'VariableNames', ...
        {'Run','Plant','Stage','S1_mV','S2_mV','S3_mV','S4_mV','CB_mV','TrainTime_min'})]; %#ok<AGROW>
end
disp(T); writetable(T, fullfile(resDir,'DRIFT_summary.csv'));

function a = merge(a, b)
f = fieldnames(b); for k = 1:numel(f), a.(f{k}) = b.(f{k}); end
end
