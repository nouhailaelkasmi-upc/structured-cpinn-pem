function res = inverse_baseline_lsq(datasetFile, opts)
%INVERSE_BASELINE_LSQ  Reference identification WITHOUT a neural network:
%   nonlinear least squares on the exact solution of the same circuit,
%   using exactly the same measured data as the inverse CPINN.
%   With noise-free data it must recover the true parameters.
%
%   res = inverse_baseline_lsq(datasetFile, opts)
%   opts: identify  cell of names (default all 8)
%         init      'nominal' (default) | struct of values | scalar spread
%         nStarts   5 (start 1 = init, others random x[0.5,2] around it)
%         outFile   .mat to save (default '': not saved)

if nargin < 2, opts = struct(); end
names = {'R1','C1','R2','C2','Rohm_ref','beta','Urev_T0','gamma'};
def = struct('identify',{names},'init','nominal','nStarts',5,'outFile','','seed',3);
f = fieldnames(def);
for k = 1:numel(f)
    if ~isfield(opts,f{k}) || isempty(opts.(f{k})), opts.(f{k}) = def.(f{k}); end
end
D = load(datasetFile);
P0 = initialGuess(D, opts.init);
isFree = ismember(names, opts.identify);
pTrue = cellfun(@(n) D.trueParams.(n), names);
pInit = cellfun(@(n) P0.(n), names);
pFix  = pTrue;                         % non-identified parameters are known

nT = size(D.I_win,2); nW = size(D.I_win,1);
ym = D.U_meas(:);
expand = @(th) setFree(pFix, pInit, isFree, th);
resFun = @(th) simulateAll(expand(th), D, names) - ym;

rng(opts.seed,'twister');
lsqo = optimoptions('lsqnonlin','Display','off','MaxIterations',2000, ...
    'MaxFunctionEvaluations',2e5,'FunctionTolerance',1e-14,'StepTolerance',1e-14, ...
    'OptimalityTolerance',1e-14);
best = struct('cost',inf); tStart = tic;
for s = 1:opts.nStarts
    th0 = zeros(nnz(isFree),1);
    if s > 1, th0 = log(0.5 + 1.5*rand(nnz(isFree),1)); end
    [th, rn, ~, ef] = lsqnonlin(resFun, th0, -3*ones(size(th0)), 3*ones(size(th0)), lsqo);
    fprintf('  LSQ start %d: RMSE %.3e V (exitflag %d)\n', s, sqrt(rn/numel(ym)), ef);
    if rn < best.cost, best = struct('cost',rn,'th',th); end
end
lsqTime_s = toc(tStart);
pHat = expand(best.th);
res = struct();
res.method = "LSQ-exact"; res.names = names; res.identified = isFree;
res.pTrue = pTrue; res.pInit = pInit; res.pHat = pHat;
res.relErr_pct = 100*(pHat - pTrue)./pTrue;
res.RMSE_meas = sqrt(best.cost/numel(ym));
res.RMSE_clean = sqrt(mean((simulateAll(pHat, D, names) - D.U_clean(:)).^2));
res.time_s = lsqTime_s; res.dataset = string(datasetFile);
res.noise_sigma_V = D.noise_sigma_V;
T = table(string(names(:)), isFree(:), pTrue(:), pInit(:), pHat(:), res.relErr_pct(:), ...
    'VariableNames',{'Param','Identified','True','Init','Estimate','RelErr_pct'});
disp(T);
fprintf('LSQ baseline: RMSE(clean) %.3e V | %.1f s\n', res.RMSE_clean, lsqTime_s);
res.table = T;
if ~isempty(opts.outFile), save(opts.outFile, 'res'); end
end

function p = setFree(pFix, pInit, isFree, th)
p = pFix; p(isFree) = pInit(isFree).*exp(th(:).');
end

function y = simulateAll(p, D, names)
P = cell2struct(num2cell(p(:)), names(:), 1);
P.T0 = D.trueParams.T0; P.Tref_ohm = D.trueParams.Tref_ohm;
[nW, nT] = size(D.I_win); t = D.t_data; Tw = D.Tw; Nd = numel(t);
Y = zeros(Nd, nW, nT);
a1 = exp(-t/(P.R1*P.C1)); a2 = exp(-t/(P.R2*P.C2));
e1 = exp(-Tw/(P.R1*P.C1)); e2 = exp(-Tw/(P.R2*P.C2));
for j = 1:nT
    u1 = 0; u2 = 0;
    for k = 1:nW
        I = D.I_win(k,j); T = D.T_win(k,j);
        U1 = I*P.R1 + (u1 - I*P.R1)*a1; U2 = I*P.R2 + (u2 - I*P.R2)*a2;
        Y(:,k,j) = P.Urev_T0 - P.gamma*(T-P.T0) + U1 + U2 + ...
            I*P.Rohm_ref*exp(P.beta*(1/T - 1/P.Tref_ohm));
        u1 = I*P.R1 + (u1 - I*P.R1)*e1; u2 = I*P.R2 + (u2 - I*P.R2)*e2;
    end
end
y = Y(:);
end

function P0 = initialGuess(D, init)
P0 = D.nominal;
if isstruct(init)
    g = fieldnames(init); for k = 1:numel(g), P0.(g{k}) = init.(g{k}); end
elseif isnumeric(init)      % random spread around the TRUE values, e.g. 0.3 -> x[0.7,1.3]
    names = {'R1','C1','R2','C2','Rohm_ref','beta','Urev_T0','gamma'};
    rng(11,'twister');
    for k = 1:numel(names)
        P0.(names{k}) = D.trueParams.(names{k})*(1 + init*(2*rand-1));
    end
end
end
