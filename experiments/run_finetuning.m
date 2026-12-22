%% RUN_FINETUNING  Adapting the trained main model (3x64, alpha = 5, seed 42) to an aged cell.
%
%  Aged cells:  D1  ohmic resistance +15 %
%               D2  as D1, RC resistances +20 %, capacitances -10 %
%  Runs (all start from the trained main model; the gates keep the nominal time constants):
%    ft_*_adam25        residuals of the aged circuit, 25 Adam epochs, no labels
%    ft_*_adam100lbfgs  the same with 100 Adam epochs and 300 L-BFGS iterations
%    ft_D2_labels       residuals of the NOMINAL circuit plus voltage labels of the aged cell D2
%                       with 5 mV noise (does the data term correct wrong circuit parameters?)
%  The reference is the exact solution of the aged circuit. Finished models and evaluations are
%  skipped, so with the networks in models/ this script only evaluates them (a few minutes).
%  Output: results/finetuning/finetuning_summary.csv
addpath(fileparts(fileparts(mfilename('fullpath')))); P = cpinn_setup();
resDir = fullfile(P.results,'finetuning'); if ~isfolder(resDir), mkdir(resDir); end
init = fullfile(P.models, 'a5_3x64_seed42.mat');
ds5  = fullfile(P.data, 'dataset_alpha5.mat');
dsL  = fullfile(P.data, 'dataset_alpha5_D2_labels5mV.mat');

plants = struct('name',{'D1','D2'}, 'p',{ ...
    struct('Rohm_ref',0.002275*1.15), ...
    struct('Rohm_ref',0.002275*1.15,'R1',0.001488*1.20,'R2',0.001319*1.20, ...
           'C1',407.4*0.90,'C2',45.94*0.90)});
base = struct('arch','structured','stateHidden',[64 64 64],'voltHidden',[64 64 64], ...
    'datasetFile',ds5,'initModelFile',init,'rngSeed',42,'learnRateAdam',1e-3);
short = struct('numEpochsAdam',25,'useLBFGS',false);
long  = struct('numEpochsAdam',100,'useLBFGS',true,'lbfgsMaxIter',300);

jobs = struct('label',{},'plant',{},'opts',{});
for k = 1:2, jobs(end+1) = struct('label',['main_model_vs_' plants(k).name],'plant',k,'opts',[]); end %#ok<SAGROW>
for k = 1:2
    o = merge(base, short); o.physTrue = plants(k).p;
    jobs(end+1) = struct('label',['ft_' plants(k).name '_adam25'],'plant',k,'opts',o); %#ok<SAGROW>
    o = merge(base, long);  o.physTrue = plants(k).p;
    jobs(end+1) = struct('label',['ft_' plants(k).name '_adam100lbfgs'],'plant',k,'opts',o); %#ok<SAGROW>
end
o = merge(base, long); o.datasetFile = dsL; o.lambda_data = 1;
jobs(end+1) = struct('label','ft_D2_labels','plant',2,'opts',o);

T = table();
for j = 1:numel(jobs)
    jb = jobs(j); mf = init; tt = NaN;
    if ~isempty(jb.opts)
        mf = fullfile(P.models, ['a5_3x64_' jb.label '.mat']);
        if ~isfile(mf)
            if strcmp(jb.opts.datasetFile, dsL) && ~isfile(dsL)
                make_mismatch_dataset(ds5, dsL, plants(2).p, 5e-3, 2026);
            end
            fprintf('\n>>> [%s] %s\n', char(datetime('now','Format','HH:mm:ss')), jb.label);
            jb.opts.outFile = mf; train_cpinn(jb.opts);
        end
        q = load(mf,'trainTime_s'); tt = q.trainTime_s/60;
    end
    of = fullfile(resDir, [jb.label '_eval.mat']);
    if ~isfile(of)
        eval_cpinn(mf, struct('truth','analytic','label',jb.label,'outFile',of, ...
            'physTrue',plants(jb.plant).p,'scenarios',{{'S1','S2','S3','S4'}}));
    end
    E = load(of,'summary'); S = E.summary; g = @(s) 1e3*S.RMSE_Ucell_mean(S.Scenario == s);
    T = [T; table(string(jb.label), string(plants(jb.plant).name), g("S1"), g("S2"), g("S3"), g("S4"), tt, ...
        'VariableNames',{'Run','Cell','S1_mV','S2_mV','S3_mV','S4_mV','TrainTime_min'})]; %#ok<AGROW>
end
disp(T); writetable(T, fullfile(resDir,'finetuning_summary.csv'));

function a = merge(a, b)
f = fieldnames(b); for k = 1:numel(f), a.(f{k}) = b.(f{k}); end
end
