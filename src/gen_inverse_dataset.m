function info = gen_inverse_dataset(outFile, opts)
%GEN_INVERSE_DATASET  Synthetic "measurement" data for the inverse problem
%   (identification of the temperature-dependent EEC parameters).
%
%   Each trajectory starts from rest (Uc1 = Uc2 = 0) and is a sequence of
%   nWin windows of length Tw with constant current and temperature inside
%   each window (the same piecewise-constant structure the CPINN assumes).
%   Only I, T and the terminal voltage are "measured"; the internal states
%   Uc1, Uc2 are stored only as ground truth for evaluation.
%
%   Every window is simulated separately and the true terminal states are
%   handed to the next window, exactly as in the forward datasets, so the
%   voltage jump at a current step never falls on a sampled point
%   (samples are taken at t in [delta, Tw-delta] inside each window).
%
%   info = gen_inverse_dataset(outFile, opts)
%
%   opts (all optional)
%     nTraj 24, nWin 20, Tw 5*tau1 (3.031 s)
%     N_colloc 200      collocation points per window (for the CPINN)
%     N_data 100        measured samples per window
%     delta 1e-4        [s] distance of the first/last sample from the window edges
%     Tchange 4         temperature changes every Tchange windows
%     pZeroCurrent 0.15 probability of a zero-current window
%     noise_sigma_V 0   Gaussian measurement noise on the voltage
%     plant  'nominal' (Table 1 of the article) | 'aged' (see below) | struct
%     truth  'simulink' (PEM_EEC_3, default) | 'analytic' (exact solution)
%     seed 7
%
%   'aged' plant: R1 x1.15, C1 x0.90, R2 x1.20, C2 x0.85, Rohm_ref x1.30,
%   beta x0.90, Urev_T0 x1.00, gamma x1.20  (a degraded cell whose
%   parameters differ from the nominal values used as initial guesses).

if nargin < 2, opts = struct(); end
nom = nominalParams();
def = struct('nTraj',24,'nWin',20,'Tw',5*nom.R1*nom.C1,'N_colloc',200,'N_data',100, ...
    'delta',1e-4,'Tchange',4,'pZeroCurrent',0.15,'noise_sigma_V',0, ...
    'plant','nominal','truth','simulink','seed',7,'mdl','PEM_EEC_3','modelDir','', ...
    'I_max',192,'T_min',293.15,'T_max',353.15);
f = fieldnames(def);
for k = 1:numel(f)
    if ~isfield(opts,f{k}) || isempty(opts.(f{k})), opts.(f{k}) = def.(f{k}); end
end
here = fileparts(mfilename('fullpath'));
if isempty(opts.modelDir), opts.modelDir = fullfile(fileparts(here),'simulink'); end

%% ---------------- true plant ----------------
if isstruct(opts.plant)
    P = nom; g = fieldnames(opts.plant);
    for k = 1:numel(g), P.(g{k}) = opts.plant.(g{k}); end
    plantName = "custom";
else
    switch lower(opts.plant)
        case 'nominal', P = nom;
        case 'aged'
            fac = struct('R1',1.15,'C1',0.90,'R2',1.20,'C2',0.85,'Rohm_ref',1.30, ...
                'beta',0.90,'Urev_T0',1.00,'gamma',1.20);
            P = nom; g = fieldnames(fac);
            for k = 1:numel(g), P.(g{k}) = nom.(g{k})*fac.(g{k}); end
        otherwise, error('Unknown plant %s', opts.plant);
    end
    plantName = string(opts.plant);
end
P.tau1 = P.R1*P.C1; P.tau2 = P.R2*P.C2;

%% ---------------- excitation design ----------------
rng(opts.seed, 'twister');
nT = opts.nTraj; nW = opts.nWin; Tw = opts.Tw;
I_win = zeros(nW, nT); T_win = zeros(nW, nT);
for j = 1:nT
    I = opts.I_max*rand(nW,1);
    I(rand(nW,1) < opts.pZeroCurrent) = 0;
    nTblk = ceil(nW/opts.Tchange);
    Tb = opts.T_min + (opts.T_max-opts.T_min)*rand(nTblk,1);
    T = repelem(Tb, opts.Tchange); T = T(1:nW);
    I_win(:,j) = I; T_win(:,j) = T;
end

s = linspace(0,1,opts.N_colloc).';  t_colloc = (s.^2)*Tw;               % clustered at window start
u = linspace(0,1,opts.N_data).';    t_data = opts.delta + (Tw-2*opts.delta)*u.^2;
Nd = opts.N_data;

U_clean = zeros(Nd, nW, nT); Uc1_true = U_clean; Uc2_true = U_clean;
Uc1_0_true = zeros(nW, nT); Uc2_0_true = zeros(nW, nT);
u1 = zeros(1,nT); u2 = zeros(1,nT);
tStart = tic;

useSim = strcmpi(opts.truth,'simulink');
if useSim
    addpath(opts.modelDir); load_system(opts.mdl);
    % tight solver tolerances, set once in memory (not saved to the .slx);
    % with Fast Restart they cannot be changed per simulation
    oldTol = {get_param(opts.mdl,'RelTol'), get_param(opts.mdl,'AbsTol')};
    set_param(opts.mdl, 'RelTol','1e-8', 'AbsTol','1e-10');
    restoreTol = onCleanup(@() set_param(opts.mdl, 'RelTol',oldTol{1}, 'AbsTol',oldTol{2}));
    mv = struct('R1',P.R1,'C1',P.C1,'R2',P.R2,'C2',P.C2,'Rohm_ref',P.Rohm_ref, ...
        'beta',P.beta,'Tref_ohm',P.Tref_ohm,'T0',P.T0,'gamma',P.gamma,'Urev_T0',P.Urev_T0);
    mvf = fieldnames(mv);
    tOut = [t_data; Tw];
end

for k = 1:nW
    Uc1_0_true(k,:) = u1; Uc2_0_true(k,:) = u2;
    if useSim
        in = repmat(Simulink.SimulationInput(opts.mdl), nT, 1);
        for j = 1:nT
            x = Simulink.SimulationInput(opts.mdl);
            for q = 1:numel(mvf), x = x.setVariable(mvf{q}, mv.(mvf{q})); end
            x = x.setVariable('Uc1_0', u1(j)); x = x.setVariable('Uc2_0', u2(j));
            x = x.setVariable('i_sig', timeseries(I_win(k,j)*[1;1], [0;Tw]));
            x = x.setVariable('Tcell', timeseries(T_win(k,j)*[1;1], [0;Tw]));
            x = x.setVariable('tOut', tOut);
            x = x.setModelParameter('StopTime', num2str(Tw,17), 'ReturnWorkspaceOutputs','on', ...
                'OutputOption','SpecifiedOutputTimes','OutputTimes','tOut');
            in(j) = x;
        end
        out = sim(in, 'ShowProgress','off', 'UseFastRestart','on');
        for j = 1:nT
            if ~isempty(out(j).ErrorMessage), error(out(j).ErrorMessage); end
            Us = out(j).get('Ucell'); A = out(j).get('Uc1'); B = out(j).get('Uc2');
            ts = Us.time(:);
            U_clean(:,k,j)  = interp1(ts, Us.signals.values(:), t_data, 'pchip');
            Uc1_true(:,k,j) = interp1(ts, A.signals.values(:),  t_data, 'pchip');
            Uc2_true(:,k,j) = interp1(ts, B.signals.values(:),  t_data, 'pchip');
            u1(j) = interp1(ts, A.signals.values(:), Tw, 'pchip');
            u2(j) = interp1(ts, B.signals.values(:), Tw, 'pchip');
        end
    else
        for j = 1:nT
            [U_clean(:,k,j), Uc1_true(:,k,j), Uc2_true(:,k,j)] = ...
                eecWindow(P, t_data, I_win(k,j), T_win(k,j), u1(j), u2(j));
            [~, a1, a2] = eecWindow(P, Tw, I_win(k,j), T_win(k,j), u1(j), u2(j));
            u1(j) = a1; u2(j) = a2;
        end
    end
end
genTime_s = toc(tStart);

% exact-solution check (Simulink accuracy)
Uex = zeros(size(U_clean));
for j = 1:nT
    for k = 1:nW
        Uex(:,k,j) = eecWindow(P, t_data, I_win(k,j), T_win(k,j), Uc1_0_true(k,j), Uc2_0_true(k,j));
    end
end
truthVsExact_RMSE = sqrt(mean((U_clean(:)-Uex(:)).^2));

rng(opts.seed + 1, 'twister');
U_meas = U_clean + opts.noise_sigma_V*randn(size(U_clean));

trueParams = P; nominal = nom; noise_sigma_V = opts.noise_sigma_V; %#ok<NASGU>
genOpts = opts; %#ok<NASGU>
save(outFile, 'Tw','t_colloc','t_data','I_win','T_win','U_meas','U_clean', ...
    'Uc1_true','Uc2_true','Uc1_0_true','Uc2_0_true','trueParams','nominal', ...
    'noise_sigma_V','plantName','genOpts','genTime_s','truthVsExact_RMSE','-v7.3');
fprintf(['Saved %s | plant %s | %d traj x %d windows | noise %.3g mV | ' ...
    'truth %s (RMSE vs exact %.2e V) | %.1f s\n'], outFile, plantName, nT, nW, ...
    1e3*opts.noise_sigma_V, opts.truth, truthVsExact_RMSE, genTime_s);
info = struct('outFile',outFile,'truthVsExact_RMSE',truthVsExact_RMSE,'genTime_s',genTime_s);
end

function [U, U1, U2] = eecWindow(P, t, I, T, u10, u20)
U1 = I*P.R1 + (u10 - I*P.R1).*exp(-t/(P.R1*P.C1));
U2 = I*P.R2 + (u20 - I*P.R2).*exp(-t/(P.R2*P.C2));
U = P.Urev_T0 - P.gamma*(T - P.T0) + U1 + U2 + I*P.Rohm_ref*exp(P.beta*(1/T - 1/P.Tref_ohm));
end

function P = nominalParams()
P = struct('R1',0.001488,'C1',407.4,'R2',0.001319,'C2',45.94,'Rohm_ref',0.002275, ...
    'beta',1268,'Urev_T0',1.229,'gamma',0.9e-3,'T0',298.15,'Tref_ohm',303);
end
