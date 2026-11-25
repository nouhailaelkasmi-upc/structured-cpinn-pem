function [results, summary] = eval_cpinn(modelFile, opts)
%EVAL_CPINN  Rollout evaluation of a trained CPINN (scenarios of Table 2 of the article).
%
%   [results, summary] = eval_cpinn(modelFile, opts)
%
%   Scenarios (every rollout scenario lasts 100*tau1 = 60.62 s, independent of
%   alpha, except S5 which is one call of 2*Ttrain):
%     S1  Tw = Ttrain,    in-range sequential rollout, H = 100*tau1/Ttrain windows
%     S2  Tw = Ttrain/20, many short windows (Tw << Ttrain), in-range inputs
%     S3  quasi-continuous profile, Tw = 0.1 s, H = 606, variants A/B/C
%     S4  Tw = Ttrain,    out-of-distribution amplitudes, variants A/B/C
%     S5  direct prediction, Tw = 2*Ttrain, H = 1, 30 random cases
%   plus a model-independent common benchmark for the alpha sweep:
%     CB  60.6 s horizon, inputs change every 10*tau1 = 6.062 s (I and T),
%         each model rolls out with the largest Tw <= Ttrain that divides
%         the input interval; errors on one common 1 ms grid, number of
%         network calls and CPU time of the rollout are reported.
%
%   Random cases are seeded by (scenario, variant, rollout) only, so every
%   model is tested on the same input sequences.
%
%   opts (optional):
%     truth      'analytic' (default: exact solution of the linear circuit) or
%                'simulink' (PEM_EEC_3). CB always uses the analytic solution
%                on its 1 ms grid.
%     scenarios  subset, e.g. {'S1','S2','S3','S4','S5','CB'} (default all)
%     nRoll      [3 3 1 3 30 5] rollouts for S1..S5, CB
%     outFile    .mat to save (default: <repo>/results/<model>_eval.mat)
%     label      text label for the model (default: file name)
%     modelDir   folder with PEM_EEC_3.slx (default: <repo>/simulink)
%     physTrue   struct with fields R1,C1,R2,C2,Rohm_ref of an aged plant: the reference is then the
%                exact solution with these values, while the gates keep the nominal time constants
%     seedOffset added to every RNG seed (default 0 = test scenarios); use e.g.
%                5e6 for a validation set disjoint from the test cases

if nargin < 2, opts = struct(); end
here = fileparts(mfilename('fullpath'));
mDir = fullfile(fileparts(here), 'simulink');
def = struct('truth','analytic','scenarios',{{'S1','S2','S3','S4','S5','CB'}}, ...
    'nRoll',[3 3 1 3 30 5],'outFile','','label','', ...
    'modelDir',mDir,'mdl','PEM_EEC_3','seedOffset',0,'physTrue',struct());
f = fieldnames(def);
for k = 1:numel(f)
    if ~isfield(opts,f{k}) || isempty(opts.(f{k})), opts.(f{k}) = def.(f{k}); end
end
[~, mname] = fileparts(modelFile);
if isempty(opts.label), opts.label = mname; end
if isempty(opts.outFile)
    rd = fullfile(fileparts(here),'results'); if ~isfolder(rd), mkdir(rd); end
    opts.outFile = fullfile(rd, [mname '_eval.mat']);
end
addpath(opts.modelDir);

%% ---------------- load model ----------------
M = load(modelFile);
net = loadNet(M);
net.truth = net.phys;
pt_ = fieldnames(opts.physTrue);
for k_ = 1:numel(pt_), net.truth.(pt_{k_}) = opts.physTrue.(pt_{k_}); end
net.truth.tau1 = net.truth.R1*net.truth.C1; net.truth.tau2 = net.truth.R2*net.truth.C2;
fprintf('\n=== eval_cpinn: %s | arch=%s | Ttrain=%.4f s | truth=%s ===\n', ...
    opts.label, net.arch, net.Ttrain, opts.truth);

if strcmp(opts.truth,'simulink')
    pv = net.phys; fv = fieldnames(pv);
    for k = 1:numel(fv), assignin('base', fv{k}, pv.(fv{k})); end
    load_system(opts.mdl);
end

%% ---------------- scenario table ----------------
Ttrain = net.Ttrain; Imax = net.I_scale; Tmn = net.T_min; Tmx = net.T_max;
Tend = 100*net.phys.tau1;                       % 60.62 s
SC = struct('id',{'S1','S2','S3','S4','S5'}, ...
    'Tw',{Ttrain, Ttrain/20, 0.1, Ttrain, 2*Ttrain}, ...
    'H',{round(Tend/Ttrain), round(Tend/(Ttrain/20)), 606, round(Tend/Ttrain), 1}, ...
    'Npts',{800, 400, 120, 800, 1600}, ...
    'type',{'inrange','inrange','smooth60','ood','long'}, ...
    'variants',{{'A','B','C'},{'A','B','C'},{'A','B','C'},{'A','B','C'},{'single'}});
results = table();

for sIdx = 1:5
    sc = SC(sIdx);
    if ~any(strcmp(opts.scenarios, sc.id)), continue; end
    nR = opts.nRoll(sIdx);
    for vIdx = 1:numel(sc.variants)
        v = sc.variants{vIdx};
        for r = 1:nR
            rng(opts.seedOffset + 10000*sIdx + 100*vIdx + r, 'twister');
            cs = makeCase(sc, v, Imax, Tmn, Tmx, net);
            switch opts.truth
                case 'simulink', tr = truthSimulink(opts.mdl, net, cs);
                otherwise,       tr = truthAnalytic(net, cs);
            end
            tc = tic;
            pr = rolloutCPINN(net, cs);
            cpu = toc(tc);
            row = mkRow(opts.label, net, sc.id, v, r, cs, tr, pr, sc.H, cpu);
            results = [results; row]; %#ok<AGROW>
        end
        fprintf('  %s variant %s done\n', sc.id, v);
    end
end

%% ---------------- common benchmark ----------------
if any(strcmp(opts.scenarios,'CB'))
    Dseg = 10*net.phys.tau1; nSeg = 10; dtE = 1e-3;
    nWin = ceil(Dseg/Ttrain - 1e-4); TwCB = Dseg/nWin;   % tolerance: Tsim is stored in single precision
    for r = 1:opts.nRoll(6)
        rng(opts.seedOffset + 990000 + r, 'twister');
        Tlo = Tmn + 0.05*(Tmx-Tmn); Thi = Tmx - 0.05*(Tmx-Tmn);
        Iseg = Imax*(0.05 + 0.90*rand(nSeg,1));
        Tseg = Tlo + (Thi-Tlo)*rand(nSeg,1);
        U10 = rand*Imax*net.phys.R1; U20 = rand*Imax*net.phys.R2;
        tg = (0:dtE:nSeg*Dseg - dtE/2).';
        % truth (exact) on the grid
        [trU, trU1, trU2] = analyticOnGrid(net.truth, tg, Dseg, Iseg, Tseg, U10, U20);
        % CPINN rollout on the same grid
        tc = tic;
        prU = zeros(size(tg)); prU1 = prU; prU2 = prU;
        u1 = U10; u2 = U20; nCalls = 0;
        for sgm = 1:nSeg
            for w = 1:nWin
                t0 = (sgm-1)*Dseg + (w-1)*TwCB;
                idx = find(tg >= t0 - 1e-12 & tg < t0 + TwCB - 1e-12);
                tl = [tg(idx) - t0; TwCB];
                [a1, a2, aU] = cpinnWindow(net, tl, Iseg(sgm), Tseg(sgm), u1, u2);
                nCalls = nCalls + 1;
                prU(idx) = aU(1:end-1); prU1(idx) = a1(1:end-1); prU2(idx) = a2(1:end-1);
                u1 = a1(end); u2 = a2(end);
            end
        end
        cpu = toc(tc);
        row = table(string(opts.label), string(net.arch), net.Ttrain, "CB", "C", r, ...
            TwCB, nSeg*nWin, nCalls, cpu, ...
            rmse(prU1,trU1), rmse(prU2,trU2), rmse(prU,trU), max(abs(prU-trU)), ...
            'VariableNames', rowNames());
        results = [results; row]; %#ok<AGROW>
    end
    fprintf('  CB done (Tw = %.4f s, %d calls per rollout)\n', TwCB, nSeg*nWin);
end

%% ---------------- summary & save ----------------
[G, scn] = findgroups(results.Scenario);
summary = table(repmat(string(opts.label),numel(scn),1), repmat(string(net.arch),numel(scn),1), ...
    repmat(net.Ttrain,numel(scn),1), scn, ...
    splitapply(@numel, results.RMSE_Ucell, G), ...
    splitapply(@mean, results.RMSE_Ucell, G), splitapply(@std, results.RMSE_Ucell, G), ...
    splitapply(@max, results.MaxAbsErr_Ucell, G), ...
    splitapply(@mean, results.NetCalls, G), splitapply(@mean, results.CPU_s, G), ...
    'VariableNames', {'Model','Arch','Ttrain','Scenario','N','RMSE_Ucell_mean', ...
    'RMSE_Ucell_std','MaxAbsErr_Ucell','NetCalls_mean','CPU_s_mean'});
disp(summary);
evalOpts = opts; %#ok<NASGU>
save(opts.outFile, 'results', 'summary', 'evalOpts');
writetable(summary, strrep(opts.outFile, '.mat', '_summary.csv'));
fprintf('Saved %s\n', opts.outFile);
end

%% =====================================================================
function net = loadNet(M)
if isfield(M,'params_to_save') && ~isempty(M.params_to_save), P = M.params_to_save;
elseif isfield(M,'bestParams'), P = M.bestParams; else, P = M.params; end
c = M.trainingConfig;
net = struct();
if isfield(c,'arch'), net.arch = char(c.arch); else, net.arch = 'structured'; end
br = fieldnames(P);
for ib = 1:numel(br)
    for i = 1:numel(P.(br{ib}).W)
        net.(br{ib}).W{i} = double(gather(extractdata(P.(br{ib}).W{i})));
        net.(br{ib}).b{i} = double(gather(extractdata(P.(br{ib}).b{i})));
    end
end
net.Ttrain = double(c.Tsim); net.I_scale = double(c.I_scale);
net.Uc1s = double(c.Uc1_scale); net.Uc2s = double(c.Uc2_scale);
net.Us = double(c.U_scale); net.T_min = double(c.T_min); net.T_max = double(c.T_max);
if isfield(c,'stateAct'), net.stateAct = char(c.stateAct); end
if isfield(c,'voltAct'),  net.voltAct  = char(c.voltAct);  end
if isfield(c,'singleAct'), net.singleAct = char(c.singleAct); else, net.singleAct = 'tanh'; end
ph = struct('R1',c.R1,'C1',c.C1,'R2',c.R2,'C2',c.C2,'Rohm_ref',c.Rohm_ref, ...
    'Urev_T0',c.Urev_T0,'T0',c.T_ref_u,'gamma',c.gamma_Urev,'Tref_ohm',c.T_ref_ohm);
if isfield(c,'beta_R'), ph.beta = c.beta_R; else, ph.beta = 1268; end
ph.beta_R = ph.beta;
f = fieldnames(ph); for k = 1:numel(f), ph.(f{k}) = double(ph.(f{k})); end
ph.tau1 = ph.R1*ph.C1; ph.tau2 = ph.R2*ph.C2;
net.phys = ph;
end

function y = mlp(p, x, act)
y = x;
for i = 1:numel(p.W)
    y = p.W{i}*y + p.b{i};
    if i < numel(p.W)
        if strcmpi(act,'tanh'), y = tanh(y); else, y = 0.5.*y.*(1+erf(y./sqrt(2))); end
    end
end
end

function [Uc1, Uc2, U] = cpinnWindow(net, tl, I, T, u10, u20)
n = numel(tl); tl = tl(:);
X = [tl.'/net.Ttrain; (I/net.I_scale)*ones(1,n); (u10/net.Uc1s)*ones(1,n); ...
     (u20/net.Uc2s)*ones(1,n); (2*(T-net.T_min)/(net.T_max-net.T_min)-1)*ones(1,n)];
if strcmp(net.arch,'single')
    y = mlp(net.single, X, net.singleAct); h1 = y(1,:).'; h2 = y(2,:).'; Un = y(3,:).';
else
    yS = mlp(net.state, X(1:4,:), net.stateAct); yV = mlp(net.volt, X, net.voltAct);
    h1 = yS(1,:).'; h2 = yS(2,:).'; Un = yV(1,:).';
end
g1 = (1-exp(-tl/net.phys.tau1))/max(1-exp(-net.Ttrain/net.phys.tau1),1e-12);
g2 = (1-exp(-tl/net.phys.tau2))/max(1-exp(-net.Ttrain/net.phys.tau2),1e-12);
Uc1 = u10 + g1.*h1*net.Uc1s; Uc2 = u20 + g2.*h2*net.Uc2s; U = Un*net.Us;
end

function cs = makeCase(sc, v, Imax, Tmn, Tmx, net)
cs = struct('Tw',sc.Tw,'H',sc.H,'Npts',sc.Npts);
cs.t_local = linspace(0, sc.Tw, sc.Npts).';
cs.Uc1_init = rand*Imax*net.phys.R1; cs.Uc2_init = rand*Imax*net.phys.R2;
Tm = 0.05*(Tmx-Tmn); Tlo = Tmn+Tm; Thi = Tmx-Tm; H = sc.H;
Ic = Imax*(0.15+0.70*rand); Tc = Tlo+(Thi-Tlo)*rand;
switch sc.type
    case 'inrange'
        Ir = Imax*(0.05+0.90*rand(H,1)); Tr = Tlo+(Thi-Tlo)*rand(H,1);
    case 'ood'
        Ir = Imax*(0.10+0.80*rand(H,1)); k = randperm(H, max(1,ceil(0.3*H)));
        Ir(k) = Imax*(1.05+(1.5-1.05)*rand(numel(k),1));
        Tr = Tlo+(Thi-Tlo)*rand(H,1); k = randperm(H, max(1,ceil(0.3*H)));
        for j = k, if rand < 0.5, Tr(j) = Tmn-8*rand; else, Tr(j) = Tmx+8*rand; end, end
    case 'smooth60'
        dur = [6 8 6 10 6 8 6]*(60.6/50);
        Ir = smoothProfile(H, sc.Tw, dur, 80, 150, 190, 4, 120);
        Rg = Tmx-Tmn; cl = @(x) min(max(x,Tmn+1),Tmx-1);
        Tr = smoothProfile(H, sc.Tw, dur, cl(Tmn+0.45*Rg), cl(Tmn+0.70*Rg), ...
            cl(Tmn+0.88*Rg), 2, cl(Tmn+0.55*Rg));
        Ic = Imax*0.45; Tc = cl(Tmn+0.60*Rg);
    case 'long'
        Ir = Imax*(0.2+0.6*rand)*ones(H,1); Tr = (Tmn+(Tmx-Tmn)*rand)*ones(H,1);
        v = 'C';
end
switch v
    case 'A', cs.I_seq = Ir; cs.T_seq = Tc*ones(H,1);
    case 'B', cs.I_seq = Ic*ones(H,1); cs.T_seq = Tr;
    otherwise, cs.I_seq = Ir; cs.T_seq = Tr;
end
end

function seq = smoothProfile(H, Tw, dur, y1, r1, sMax, nCyc, r2)
Lw = max(1, round(dur/Tw)); Lw(end) = H - sum(Lw(1:end-1));
seq = zeros(H,1); k0 = 1;
put = @(s) s(:);
s1 = y1*ones(Lw(1),1); seq(k0:k0+Lw(1)-1) = s1; k0 = k0+Lw(1);
s2 = put(linspace(s1(end), r1, Lw(2))); seq(k0:k0+Lw(2)-1) = s2; k0 = k0+Lw(2);
s3 = s2(end)*ones(Lw(3),1); seq(k0:k0+Lw(3)-1) = s3; k0 = k0+Lw(3);
tt = put(linspace(0, dur(4), Lw(4)));
s4 = s3(end) + (sMax-s3(end))*sin(2*pi*nCyc*tt/dur(4)); seq(k0:k0+Lw(4)-1) = s4; k0 = k0+Lw(4);
s5 = s4(end)*ones(Lw(5),1); seq(k0:k0+Lw(5)-1) = s5; k0 = k0+Lw(5);
s6 = put(linspace(s5(end), r2, Lw(6))); seq(k0:k0+Lw(6)-1) = s6; k0 = k0+Lw(6);
seq(k0:k0+Lw(7)-1) = s6(end);
end

function pr = rolloutCPINN(net, cs)
N = cs.Npts; H = cs.H; pr = struct('U',zeros(N*H,1),'Uc1',zeros(N*H,1),'Uc2',zeros(N*H,1));
u1 = cs.Uc1_init; u2 = cs.Uc2_init;
for k = 1:H
    [a1, a2, aU] = cpinnWindow(net, cs.t_local, cs.I_seq(k), cs.T_seq(k), u1, u2);
    id = (k-1)*N + (1:N);
    pr.U(id) = aU; pr.Uc1(id) = a1; pr.Uc2(id) = a2;
    u1 = a1(end); u2 = a2(end);
end
end

function tr = truthAnalytic(net, cs)
p = net.truth; N = cs.Npts; H = cs.H; t = cs.t_local;
tr = struct('U',zeros(N*H,1),'Uc1',zeros(N*H,1),'Uc2',zeros(N*H,1));
u1 = cs.Uc1_init; u2 = cs.Uc2_init;
for k = 1:H
    I = cs.I_seq(k); T = cs.T_seq(k);
    a1 = I*p.R1 + (u1 - I*p.R1)*exp(-t/p.tau1);
    a2 = I*p.R2 + (u2 - I*p.R2)*exp(-t/p.tau2);
    id = (k-1)*N + (1:N);
    tr.Uc1(id) = a1; tr.Uc2(id) = a2; tr.U(id) = UrevRohm(p, T, I) + a1 + a2;
    u1 = a1(end); u2 = a2(end);
end
end

function U0 = UrevRohm(p, T, I)
U0 = p.Urev_T0 - p.gamma*(T - p.T0) + I*p.Rohm_ref*exp(p.beta*(1/T - 1/p.Tref_ohm));
end

function [U, U1, U2] = analyticOnGrid(p, tg, Dseg, Iseg, Tseg, u1, u2)
U = zeros(size(tg)); U1 = U; U2 = U;
for s = 1:numel(Iseg)
    t0 = (s-1)*Dseg; idx = find(tg >= t0 - 1e-12 & tg < t0 + Dseg - 1e-12);
    tl = tg(idx) - t0; I = Iseg(s);
    U1(idx) = I*p.R1 + (u1 - I*p.R1)*exp(-tl/p.tau1);
    U2(idx) = I*p.R2 + (u2 - I*p.R2)*exp(-tl/p.tau2);
    U(idx) = UrevRohm(p, Tseg(s), I) + U1(idx) + U2(idx);
    u1 = I*p.R1 + (u1 - I*p.R1)*exp(-Dseg/p.tau1);
    u2 = I*p.R2 + (u2 - I*p.R2)*exp(-Dseg/p.tau2);
end
end

function tr = truthSimulink(mdl, net, cs)
p = net.phys; fv = fieldnames(p);
N = cs.Npts; H = cs.H; t = cs.t_local;
tr = struct('U',zeros(N*H,1),'Uc1',zeros(N*H,1),'Uc2',zeros(N*H,1));
u1 = cs.Uc1_init; u2 = cs.Uc2_init;
for k = 1:H
    in = Simulink.SimulationInput(mdl);
    for q = 1:numel(fv), in = in.setVariable(fv{q}, p.(fv{q})); end
    in = in.setVariable('Uc1_0', u1); in = in.setVariable('Uc2_0', u2);
    in = in.setVariable('i_sig', timeseries(cs.I_seq(k)*ones(size(t)), t));
    in = in.setVariable('Tcell', timeseries(cs.T_seq(k)*ones(size(t)), t));
    in = in.setModelParameter('StopTime', num2str(cs.Tw,17), 'ReturnWorkspaceOutputs','on');
    so = sim(in);
    Us = so.get('Ucell'); U1s = so.get('Uc1'); U2s = so.get('Uc2');
    ts = Us.time(:);
    a = interp1(ts, Us.signals.values(:), t, 'pchip', 'extrap');
    a1 = interp1(ts, U1s.signals.values(:), t, 'pchip', 'extrap');
    a2 = interp1(ts, U2s.signals.values(:), t, 'pchip', 'extrap');
    id = (k-1)*N + (1:N);
    tr.U(id) = a; tr.Uc1(id) = a1; tr.Uc2(id) = a2;
    u1 = a1(end); u2 = a2(end);
end
end

function e = rmse(a, b), e = sqrt(mean((a(:)-b(:)).^2)); end

function n = rowNames()
n = {'Model','Arch','Ttrain','Scenario','Variant','Rollout','Tw','Windows', ...
    'NetCalls','CPU_s','RMSE_Uc1','RMSE_Uc2','RMSE_Ucell','MaxAbsErr_Ucell'};
end

function row = mkRow(label, net, sid, v, r, cs, tr, pr, H, cpu)
row = table(string(label), string(net.arch), net.Ttrain, string(sid), string(v), r, ...
    cs.Tw, H, H, cpu, rmse(pr.Uc1,tr.Uc1), rmse(pr.Uc2,tr.Uc2), rmse(pr.U,tr.U), ...
    max(abs(pr.U - tr.U)), 'VariableNames', rowNames());
end
