%% RUN_IDENTIFICATION  Circuit parameters of an aged cell from its terminal voltage.
%
%  1) measurement data of the aged cell with 0, 1 and 5 mV noise (provided in data/)
%  2) inverse CPINN (about two hours per case; the trained cases are provided in models/)
%       full8_noise{0,1,5}mV   all eight parameters, unknown window initial states
%       full8_knownstates      the same without noise and with known window initial states
%       thermal4_noise0mV      only Rohm_ref, beta, Urev_T0 and gamma
%  3) least squares on the exact circuit solution with the 5 mV data (seconds)
%  Finished cases are skipped. Output: results/identification_summary.csv
addpath(fileparts(fileparts(mfilename('fullpath')))); P = cpinn_setup();
all8 = {'R1','C1','R2','C2','Rohm_ref','beta','Urev_T0','gamma'};
dsFile = @(mV) fullfile(P.data, sprintf('identification_noise%dmV.mat', mV));
for mV = [0 1 5]
    if ~isfile(dsFile(mV)), gen_inverse_dataset(dsFile(mV), struct('plant','aged','noise_sigma_V',mV*1e-3)); end
end

cases = {'full8_noise0mV',    0, all8,      false;
         'full8_noise1mV',    1, all8,      false;
         'full8_noise5mV',    5, all8,      false;
         'full8_knownstates', 0, all8,      true;
         'thermal4_noise0mV', 0, all8(5:8), false};
T = table();
for c = 1:size(cases,1)
    mf = fullfile(P.models, ['inverse_' cases{c,1} '.mat']);
    if ~isfile(mf)
        fprintf('\n>>> [%s] %s\n', char(datetime('now','Format','HH:mm:ss')), cases{c,1});
        train_inverse_cpinn(struct('datasetFile',dsFile(cases{c,2}),'outFile',mf, ...
            'identify',{cases{c,3}},'knownInitialStates',cases{c,4}));
    end
    M = load(mf,'res'); T = [T; summaryRow(['inverse_' cases{c,1}], M.res)]; %#ok<AGROW>
end
res = inverse_baseline_lsq(dsFile(5));
T = [T; summaryRow('least_squares_noise5mV', res)];
disp(T); writetable(T, fullfile(P.results,'identification_summary.csv'));

function row = summaryRow(name, r)
row = table(string(name), 1e3*r.noise_sigma_V, sum(r.identified), 1e3*r.RMSE_clean, ...
    max(abs(r.relErr_pct(r.identified))), r.time_s/60, 'VariableNames', ...
    {'Case','Noise_mV','NumIdentified','RMSE_clean_mV','MaxAbsRelErr_pct','Time_min'});
for q = 1:numel(r.names), row.(['err_' r.names{q} '_pct']) = r.relErr_pct(q); end
end
