function out = train_inverse_cpinn(opts)
%TRAIN_INVERSE_CPINN  Inverse problem: identify the temperature-dependent
%   EEC parameters from measured (I, T, Ucell) with a conditional PINN.
%
%   Unknowns trained jointly:
%     theta  log-factors of the identified parameters, p = p0.*exp(theta)
%            (p0 = initial guess; default the nominal values)
%            R1 C1 R2 C2 Rohm_ref beta Urev_T0 gamma  (any subset)
%     net    state subnetwork (t, I, Uc1_0, Uc2_0) -> (h1, h2), hard IC gates
%     z      the unknown initial RC states of every window except the first
%            of each trajectory (rest, Uc = 0): "multiple shooting". They are
%            tied together by a continuity loss Uc(end of window k) =
%            Uc(start of window k+1). The internal states are never measured.
%
%   Ucell is reconstructed algebraically from the states and the CURRENT
%   parameter estimate:  U = Urev(T;theta) + Uc1 + Uc2 + I*Rohm(T;theta),
%   so the data loss acts directly on the parameters, and the ODE residual
%   (with R_i, C_i from theta) ties the states to the RC parameters.
%   The gates use FIXED time constants (from the initial guess): they only
%   need phi(0) = 0, so the hard initial condition does not depend on the
%   unknown parameters.
%
%   Loss = lambda_data*Ldata + lambda_phys*Lphys + lambda_cont*Lcont
%     Ldata  mean(((U - Umeas)/u_ref)^2)
%     Lphys  mean((r_i/s_i)^2),  s_i = I_max/C_i0
%     Lcont  mean(((Uc_end(k) - Uc_0(k+1))/Uc_scale_i)^2)
%
%   opts (required: datasetFile, outFile)
%     identify      cell of parameter names (default all 8)
%     init          'nominal' | struct | scalar spread around truth (0.3)
%     knownInitialStates  false (true = oracle ablation: true window states given)
%     hidden [128 128 128], act 'tanh'
%     numEpochs 3000, warmupEpochs 300 (parameters frozen), trajPerBatch 4
%     lrNet 1e-3, lrTheta 5e-3, lrZ 5e-3
%     lambda_data 1, lambda_phys 1, lambda_cont 1, u_ref 0.01
%     useLBFGS true, lbfgsMaxIter 1000, lbfgsTraj 12
%     lrFinalFactor 1  (e.g. 0.1: learning rates decay exponentially to 10 % at the last epoch)
%     printEvery 50, checkpointEvery 100, maxTraj [] (smoke tests)

names = {'R1','C1','R2','C2','Rohm_ref','beta','Urev_T0','gamma'};
d = struct('identify',{names},'init','nominal','knownInitialStates',false, ...
    'hidden',[128 128 128],'act','tanh','numEpochs',3000,'warmupEpochs',300, ...
    'trajPerBatch',4,'lrNet',1e-3,'lrTheta',5e-3,'lrZ',5e-3,'lambda_data',1, ...
    'lambda_phys',1,'lambda_cont',1,'u_ref',0.01,'useLBFGS',true,'lbfgsMaxIter',1000, ...
    'lbfgsTraj',12,'printEvery',50,'checkpointEvery',100,'maxTraj',[],'rngSeed',42, ...
    'resumeIfPossible',true,'checkpointFile','','lrFinalFactor',1);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(opts,f{k}) || (isempty(opts.(f{k})) && ~strcmp(f{k},'maxTraj'))
        opts.(f{k}) = d.(f{k});
    end
end
if isempty(opts.checkpointFile)
    [p,n] = fileparts(opts.outFile); opts.checkpointFile = fullfile(p,[n '_cp.mat']);
end
rng(opts.rngSeed,'twister');

%% ---------------- data ----------------
D = load(opts.datasetFile);
[nW, nT] = size(D.I_win);
if ~isempty(opts.maxTraj), nT = min(nT, opts.maxTraj); end
Tw = D.Tw; tc = D.t_colloc(:); td = D.t_data(:); N = numel(tc); Nd = numel(td);
Imax = 192; Tmin = 293.15; Tmax = 353.15;
T0 = D.trueParams.T0; Tref = D.trueParams.Tref_ohm;

P0 = D.nominal;
if isstruct(opts.init)
    g = fieldnames(opts.init); for k = 1:numel(g), P0.(g{k}) = opts.init.(g{k}); end
elseif isnumeric(opts.init)
    rng(11,'twister');
    for k = 1:numel(names), P0.(names{k}) = D.trueParams.(names{k})*(1+opts.init*(2*rand-1)); end
    rng(opts.rngSeed,'twister');
end
p0 = cellfun(@(n) P0.(n), names); pTrue = cellfun(@(n) D.trueParams.(n), names);
isFree = ismember(names, opts.identify);
pFix = pTrue;                                   % non-identified parameters are known
sc = struct('Uc1s', Imax*p0(1), 'Uc2s', Imax*p0(3), ...
    'tg1', p0(1)*p0(2), 'tg2', p0(3)*p0(4), ...   % fixed gate time constants
    's1', Imax/p0(2), 's2', Imax/p0(4), 'Tw', Tw, 'T0', T0, 'Tref', Tref, ...
    'u_ref', opts.u_ref, 'Imax', Imax, 'Tmin', Tmin, 'Tmax', Tmax);

fprintf('\n=== train_inverse_cpinn | %s ===\n', opts.outFile);
fprintf('Dataset %s | plant %s | %d traj x %d windows | noise %.3g mV\n', ...
    opts.datasetFile, D.plantName, nT, nW, 1e3*D.noise_sigma_V);
fprintf('Identified: %s | oracle initial states: %d\n', strjoin(names(isFree),', '), opts.knownInitialStates);

%% ---------------- trainables ----------------
L = struct();
if opts.resumeIfPossible && isfile(opts.checkpointFile)
    C = load(opts.checkpointFile);
    L = C.L; mom = C.mom; hist = C.hist; startEpoch = C.epoch + 1; it = C.it;
    phase = C.phase; elapsed0 = C.elapsed_s;
    fprintf('Resuming from checkpoint (epoch %d, phase %s)\n', C.epoch, phase);
else
    L.net = struct('state', initMLP(4, opts.hidden, 2));
    L.theta = dlarray(zeros(nnz(isFree),1,'single'));
    L.z1 = dlarray(zeros(nW, nT, 'single'));   % normalised window initial states
    L.z2 = dlarray(zeros(nW, nT, 'single'));
    mom = initMoments(L);
    hist = struct('epoch',[],'loss',[],'Ldata',[],'Lphys',[],'Lcont',[],'pHat',[],'relErr',[]);
    startEpoch = 1; it = 0; phase = 'adam'; elapsed0 = 0;
end
tStart = tic; elapsed = @() elapsed0 + toc(tStart);

%% ---------------- Adam ----------------
if strcmp(phase,'adam')
    nB = ceil(nT/opts.trajPerBatch);
    for epoch = startEpoch:opts.numEpochs
        order = randperm(nT); acc = zeros(1,4);
        for b = 1:nB
            ids = order((b-1)*opts.trajPerBatch+1 : min(b*opts.trajPerBatch, nT));
            batch = buildBatch(D, ids, tc, td, sc, opts.knownInitialStates);
            [loss, G, aux] = dlfeval(@lossFun, L, batch, sc, p0, pFix, isFree, opts);
            it = it + 1;
            freezeTheta = epoch <= opts.warmupEpochs;
            oe = opts; lrs = opts.lrFinalFactor^((epoch-1)/max(opts.numEpochs-1,1));   % exponential LR decay
            oe.lrNet = opts.lrNet*lrs; oe.lrTheta = opts.lrTheta*lrs; oe.lrZ = opts.lrZ*lrs;
            [L, mom] = adamStep(L, G, mom, it, oe, ids, freezeTheta);
            acc = acc + [gx(loss) gx(aux.Ld) gx(aux.Lp) gx(aux.Lc)];
        end
        acc = acc/nB;
        if mod(epoch, opts.printEvery) == 0 || epoch == 1 || epoch == opts.numEpochs
            pHat = currentParams(L, p0, pFix, isFree);
            rel = 100*(pHat - pTrue)./pTrue;
            hist.epoch(end+1,1) = epoch; hist.loss(end+1,1) = acc(1);
            hist.Ldata(end+1,1) = acc(2); hist.Lphys(end+1,1) = acc(3); hist.Lcont(end+1,1) = acc(4);
            hist.pHat(end+1,:) = pHat; hist.relErr(end+1,:) = rel;
            fprintf('Ep %4d | loss %.3e | data %.3e | phys %.3e | cont %.3e | max|err| %.2f%% | %.0f s%s\n', ...
                epoch, acc, max(abs(rel(isFree))), elapsed(), ternary(freezeTheta,' (params frozen)',''));
        end
        if mod(epoch, opts.checkpointEvery) == 0
            saveCP(opts.checkpointFile, L, mom, hist, epoch, it, 'adam', elapsed());
        end
    end
    phase = 'lbfgs';
    saveCP(opts.checkpointFile, L, mom, hist, opts.numEpochs, it, phase, elapsed());
end

%% ---------------- L-BFGS (all unknowns, subset of trajectories) ----------
if opts.useLBFGS && strcmp(phase,'lbfgs')
    ids = 1:min(opts.lbfgsTraj, nT);
    batch = buildBatch(D, ids, tc, td, sc, opts.knownInitialStates);
    Ls = L; Ls.z1 = L.z1(:,ids); Ls.z2 = L.z2(:,ids);
    obj = @(v) lbfgsObj(v, Ls, batch, sc, p0, pFix, isFree, opts);
    fo = optimoptions('fminunc','Algorithm','quasi-newton','HessianApproximation','lbfgs', ...
        'SpecifyObjectiveGradient',true,'Display','iter','MaxIterations',opts.lbfgsMaxIter, ...
        'OptimalityTolerance',1e-10,'StepTolerance',1e-12);
    fprintf('--- L-BFGS on %d trajectories ---\n', numel(ids));
    v = fminunc(obj, packAll(Ls), fo);
    Ls = unpackAll(v, Ls);
    L.net = Ls.net; L.theta = Ls.theta; L.z1(:,ids) = Ls.z1; L.z2(:,ids) = Ls.z2;
    phase = 'done';
    saveCP(opts.checkpointFile, L, mom, hist, opts.numEpochs, it, phase, elapsed());
end

%% ---------------- final evaluation (all trajectories) ----------------
pHat = currentParams(L, p0, pFix, isFree);
relErr = 100*(pHat - pTrue)./pTrue;
ev = evaluateAll(L, D, 1:nT, tc, td, sc, p0, pFix, isFree, opts);
trainTime_s = elapsed();
T = table(string(names(:)), isFree(:), pTrue(:), p0(:), pHat(:), relErr(:), ...
    'VariableNames',{'Param','Identified','True','Init','Estimate','RelErr_pct'});
disp(T);
fprintf('RMSE U vs clean %.3e V | vs meas %.3e V | state RMSE Uc1 %.3e Uc2 %.3e V | %.1f min\n', ...
    ev.RMSE_clean, ev.RMSE_meas, ev.RMSE_Uc1, ev.RMSE_Uc2, trainTime_s/60);
res = struct('method',"inverse CPINN",'names',{names},'identified',isFree,'pTrue',pTrue, ...
    'pInit',p0,'pHat',pHat,'relErr_pct',relErr,'RMSE_clean',ev.RMSE_clean, ...
    'RMSE_meas',ev.RMSE_meas,'RMSE_Uc1',ev.RMSE_Uc1,'RMSE_Uc2',ev.RMSE_Uc2, ...
    'time_s',trainTime_s,'dataset',string(opts.datasetFile),'noise_sigma_V',D.noise_sigma_V, ...
    'oracleIC',opts.knownInitialStates,'table',T);
net = gatherStruct(L.net); theta = gather(extractdata(L.theta)); %#ok<NASGU>
trainOpts = opts; scales = sc; %#ok<NASGU>
save(opts.outFile, 'res','net','theta','hist','trainOpts','scales','trainTime_s','-v7.3');
fprintf('Saved %s\n', opts.outFile);
out = res;
end

%% =====================================================================
function v = gx(x), v = double(gather(extractdata(x))); end
function o = ternary(c,a,b), if c, o = a; else, o = b; end, end

function p = initMLP(inD, hid, outD)
dims = [inD hid outD]; p = struct('W',{cell(numel(dims)-1,1)},'b',{cell(numel(dims)-1,1)});
for i = 1:numel(dims)-1
    lim = sqrt(6/(dims(i)+dims(i+1)));
    p.W{i} = dlarray(single((2*rand(dims(i+1),dims(i))-1)*lim));
    p.b{i} = dlarray(zeros(dims(i+1),1,'single'));
end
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

function b = buildBatch(D, ids, tc, td, sc, oracle)
nW = size(D.I_win,1); B = numel(ids); W = nW*B; N = numel(tc); Nd = numel(td);
I = reshape(D.I_win(:,ids), 1, W); T = reshape(D.T_win(:,ids), 1, W);
Um = reshape(D.U_meas(:,:,ids), Nd, W);
b = struct();
b.ids = ids; b.nW = nW; b.B = B; b.W = W; b.N = N; b.Nd = Nd;
b.tN  = dlarray(single(repmat(tc/sc.Tw, 1, W)));
b.tdN = dlarray(single(repmat(td/sc.Tw, 1, W)));
b.I = single(I); b.T = single(T); b.Um = single(Um);
b.IN = single(I/sc.Imax);
mask = ones(nW, B, 'single'); mask(1,:) = 0;            % first window starts at rest
b.mask = reshape(mask, 1, W);
b.oracle = oracle;
if oracle
    b.U10 = single(reshape(D.Uc1_0_true(:,ids), 1, W));
    b.U20 = single(reshape(D.Uc2_0_true(:,ids), 1, W));
end
end

function [vals] = paramVals(theta, p0, pFix, isFree)
vals = cell(1,8); j = 0;
for k = 1:8
    if isFree(k), j = j + 1; vals{k} = p0(k)*exp(theta(j)); else, vals{k} = pFix(k); end
end
end

function p = currentParams(L, p0, pFix, isFree)
th = double(gather(extractdata(L.theta)));
p = pFix; p(isFree) = p0(isFree).*exp(th(:).');
end

function [Uc1, Uc2] = states(net, act, tN, IN, z1n, z2n, U10, U20, sc)
% tN: [n x W] normalised local time; IN, z*n, U*0: [1 x W]
n = size(tN,1); W = size(tN,2);
X = [reshape(tN,1,[]); reshape(repmat(IN,n,1),1,[]); ...
     reshape(repmat(z1n,n,1),1,[]); reshape(repmat(z2n,n,1),1,[])];
y = mlp(net.state, X, act);
h1 = reshape(y(1,:), n, W); h2 = reshape(y(2,:), n, W);
t = tN*sc.Tw;
g1 = (1-exp(-t/sc.tg1))/(1-exp(-sc.Tw/sc.tg1));
g2 = (1-exp(-t/sc.tg2))/(1-exp(-sc.Tw/sc.tg2));
Uc1 = U10 + g1.*h1*sc.Uc1s;
Uc2 = U20 + g2.*h2*sc.Uc2s;
end

function [loss, G, aux] = lossFun(L, b, sc, p0, pFix, isFree, opts)
[loss, aux] = lossCore(L, b, sc, p0, pFix, isFree, opts);
G = dlgradient(loss, L);
end

function [loss, aux] = lossCore(L, b, sc, p0, pFix, isFree, opts)
v = paramVals(L.theta, p0, pFix, isFree);
[R1, C1, R2, C2, Rr, be, Ur0, ga] = v{:};
% window initial states
if b.oracle
    U10 = b.U10; U20 = b.U20; z1n = U10/sc.Uc1s; z2n = U20/sc.Uc2s;
else
    z1n = b.mask .* reshape(L.z1(:, b.ids), 1, b.W);
    z2n = b.mask .* reshape(L.z2(:, b.ids), 1, b.W);
    U10 = z1n*sc.Uc1s; U20 = z2n*sc.Uc2s;
end
% physics on collocation points
[Uc1, Uc2] = states(L.net, opts.act, b.tN, b.IN, z1n, z2n, U10, U20, sc);
d1 = dlgradient(sum(Uc1,'all'), b.tN, 'EnableHigherDerivatives', true)/sc.Tw;
d2 = dlgradient(sum(Uc2,'all'), b.tN, 'EnableHigherDerivatives', true)/sc.Tw;
r1 = (d1 + Uc1./(R1*C1) - b.I./C1)/sc.s1;
r2 = (d2 + Uc2./(R2*C2) - b.I./C2)/sc.s2;
Lp = mean(r1.^2,'all') + mean(r2.^2,'all');
% data on measured points
[A1, A2] = states(L.net, opts.act, b.tdN, b.IN, z1n, z2n, U10, U20, sc);
Ud = Ur0 - ga*(b.T - sc.T0) + A1 + A2 + b.I .* Rr .* exp(be*(1./b.T - 1/sc.Tref));
Ld = mean(((Ud - b.Um)/sc.u_ref).^2, 'all');
% continuity between consecutive windows
if b.oracle
    Lc = dlarray(single(0));
else
    [E1, E2] = states(L.net, opts.act, dlarray(ones(1,b.W,'single')), b.IN, z1n, z2n, U10, U20, sc);
    E1 = reshape(E1, b.nW, b.B); E2 = reshape(E2, b.nW, b.B);
    S1 = reshape(U10, b.nW, b.B); S2 = reshape(U20, b.nW, b.B);
    Lc = mean(((E1(1:end-1,:) - S1(2:end,:))/sc.Uc1s).^2, 'all') + ...
         mean(((E2(1:end-1,:) - S2(2:end,:))/sc.Uc2s).^2, 'all');
end
loss = opts.lambda_data*Ld + opts.lambda_phys*Lp + opts.lambda_cont*Lc;
aux = struct('Ld',Ld,'Lp',Lp,'Lc',Lc,'Ud',Ud,'A1',A1,'A2',A2);
end

function M = initMoments(L)
M = struct('it',0);
M.net_m = zeroNet(L.net); M.net_v = zeroNet(L.net);
M.th_m = L.theta*0; M.th_v = L.theta*0;
M.z1_m = L.z1*0; M.z1_v = L.z1*0; M.z2_m = L.z2*0; M.z2_v = L.z2*0;
end

function Z = zeroNet(n)
Z = n;
for i = 1:numel(n.state.W), Z.state.W{i} = n.state.W{i}*0; Z.state.b{i} = n.state.b{i}*0; end
end

function [x, m, v] = adam1(x, g, m, v, it, lr)
b1 = 0.9; b2 = 0.999;
m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g.^2;
x = x - lr*(m/(1-b1^it))./(sqrt(v/(1-b2^it)) + 1e-8);
end

function [L, M] = adamStep(L, G, M, it, opts, ids, freezeTheta)
for i = 1:numel(L.net.state.W)
    [L.net.state.W{i}, M.net_m.state.W{i}, M.net_v.state.W{i}] = adam1(L.net.state.W{i}, ...
        G.net.state.W{i}, M.net_m.state.W{i}, M.net_v.state.W{i}, it, opts.lrNet);
    [L.net.state.b{i}, M.net_m.state.b{i}, M.net_v.state.b{i}] = adam1(L.net.state.b{i}, ...
        G.net.state.b{i}, M.net_m.state.b{i}, M.net_v.state.b{i}, it, opts.lrNet);
end
if ~freezeTheta && ~isempty(L.theta)
    [L.theta, M.th_m, M.th_v] = adam1(L.theta, G.theta, M.th_m, M.th_v, it, opts.lrTheta);
end
if ~opts.knownInitialStates      % update only the windows of this batch
    [a, M.z1_m(:,ids), M.z1_v(:,ids)] = adam1(L.z1(:,ids), G.z1(:,ids), M.z1_m(:,ids), M.z1_v(:,ids), it, opts.lrZ);
    L.z1(:,ids) = a;
    [a, M.z2_m(:,ids), M.z2_v(:,ids)] = adam1(L.z2(:,ids), G.z2(:,ids), M.z2_m(:,ids), M.z2_v(:,ids), it, opts.lrZ);
    L.z2(:,ids) = a;
end
end

function v = packAll(L)
c = {};
for i = 1:numel(L.net.state.W)
    c{end+1} = extractdata(L.net.state.W{i}(:)); c{end+1} = extractdata(L.net.state.b{i}(:)); %#ok<AGROW>
end
c{end+1} = extractdata(L.theta(:)); c{end+1} = extractdata(L.z1(:)); c{end+1} = extractdata(L.z2(:));
v = double(cat(1, c{:}));
end

function L = unpackAll(v, L)
p = 1;
for i = 1:numel(L.net.state.W)
    [L.net.state.W{i}, p] = take(v, p, L.net.state.W{i});
    [L.net.state.b{i}, p] = take(v, p, L.net.state.b{i});
end
[L.theta, p] = take(v, p, L.theta); [L.z1, p] = take(v, p, L.z1); L.z2 = take(v, p, L.z2);
end

function [x, p] = take(v, p, ref)
n = numel(ref); x = dlarray(reshape(single(v(p:p+n-1)), size(ref))); p = p + n;
end

function [f, g] = lbfgsObj(v, Ls, b, sc, p0, pFix, isFree, opts)
Ls = unpackAll(v, Ls);
b.ids = 1:b.B;                       % Ls.z* already restricted to these trajectories
[loss, G] = dlfeval(@lossFun, Ls, b, sc, p0, pFix, isFree, opts);
if opts.knownInitialStates, G.z1 = G.z1*0; G.z2 = G.z2*0; end
f = double(gather(extractdata(loss))); g = packAll(G);
end

function ev = evaluateAll(L, D, ids, tc, td, sc, p0, pFix, isFree, opts)
se = zeros(1,4); n = 0;
for j = ids
    b = buildBatch(D, j, tc, td, sc, opts.knownInitialStates);
    Lj = L; Lj.z1 = L.z1(:,j); Lj.z2 = L.z2(:,j); b.ids = 1;
    [~, aux] = dlfeval(@lossCore, Lj, b, sc, p0, pFix, isFree, opts);   % dlgradient needs tracing
    Ud = gather(extractdata(aux.Ud)); A1 = gather(extractdata(aux.A1)); A2 = gather(extractdata(aux.A2));
    Uc = reshape(D.U_clean(:,:,j), size(Ud)); Um = reshape(D.U_meas(:,:,j), size(Ud));
    T1 = reshape(D.Uc1_true(:,:,j), size(Ud)); T2 = reshape(D.Uc2_true(:,:,j), size(Ud));
    se = se + [sum((Ud-Uc).^2,'all') sum((Ud-Um).^2,'all') sum((A1-T1).^2,'all') sum((A2-T2).^2,'all')];
    n = n + numel(Ud);
end
r = sqrt(se/n);
ev = struct('RMSE_clean',r(1),'RMSE_meas',r(2),'RMSE_Uc1',r(3),'RMSE_Uc2',r(4));
end

function S = gatherStruct(S)
for i = 1:numel(S.state.W)
    S.state.W{i} = gather(extractdata(S.state.W{i})); S.state.b{i} = gather(extractdata(S.state.b{i}));
end
end

function saveCP(file, L, mom, hist, epoch, it, phase, elapsed_s) %#ok<INUSD>
save(file, 'L','mom','hist','epoch','it','phase','elapsed_s','-v7.3');
end
