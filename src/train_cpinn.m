function out = train_cpinn(opts)
%TRAIN_CPINN  Train a temperature-conditioned structured CPINN of the second-order
%   equivalent circuit of a PEM electrolyzer.
%
%   out = train_cpinn(opts)
%
%   Required fields of opts:
%     datasetFile   full path of the dataset .mat (from gen_dataset /
%                   make_noisy_dataset / make_mismatch_dataset)
%     outFile       full path of the trained-model .mat to write
%
%   Optional fields (defaults = settings of the 3x128 reference model):
%     arch          'structured' (state + voltage subnetworks, default)
%                   'single'     (one shared network -> [h1 h2 Ucell])
%     stateHidden   [128 128 128]     (structured only)
%     voltHidden    [128 128 128]     (structured only)
%     singleHidden  [128 128 128]     (single only)
%     stateAct      'tanh'            (structured only)
%     voltAct       'gelu'            (structured only)
%     singleAct     'tanh'            (single only)
%     lambda_phys   1
%     lambda_alg    1
%     lambda_data   0   (> 0 activates the supervised voltage-data loss,
%                        computed on EVERY mini-batch)
%     numEpochsAdam 1000, miniBatchEpisodes 64, learnRateAdam 1e-3,
%     gradClip 5, useLBFGS true, lbfgsEpisodes 256, lbfgsMaxIter 3000
%     maxEpisodes   []  (use only the first N episodes - for smoke tests)
%     rngSeed       42
%     useGPU        [] (auto)
%     checkpointFile  default: <outFile>_cp.mat
%     initModelFile   [] (warm start: initial weights of an existing model with the same
%                     architecture; fine-tuning after parameter drift or with new labels)
%     physTrue        struct() fields R1,C1,R2,C2,Rohm_ref that REPLACE the nominal values in the
%                     residuals and in the algebraic relation (aged plant). The gates keep the
%                     NOMINAL time constants.
%   Optional dataset field W_data (same size as Y_data): weight/mask of each labelled sample
%   (0 = unlabelled); the data loss is then the weighted mean over the labelled samples.
%
%   Notes:
%     * if the dataset contains Y_data_clean (noisy datasets), the printed
%       RMSE is computed against the clean voltage, the loss uses Y_data
%     * training is restartable: a checkpoint is written regularly and a run
%       resumes from it; a checkpoint of a different run raises an error
%     * wall-clock training time is stored (trainTime_s)

%% ---------------- defaults ----------------
d = struct();
d.arch = 'structured';
d.stateHidden = [128 128 128];  d.voltHidden = [128 128 128];
d.singleHidden = [128 128 128];
d.stateAct = 'tanh'; d.voltAct = 'gelu'; d.singleAct = 'tanh';
d.lambda_phys = 1; d.lambda_alg = 1; d.lambda_data = 0;
d.numEpochsAdam = 1000; d.miniBatchEpisodes = 64; d.learnRateAdam = 1e-3;
d.gradClip = 5;
d.useLBFGS = true; d.lbfgsEpisodes = 256; d.lbfgsMaxIter = 3000;
d.lbfgsOptimalityTol = 1e-8; d.lbfgsStepTol = 1e-12;
d.printEveryAdam = 50; d.checkpointEveryAdam = 50;
d.printEveryLBFGS = 50; d.checkpointEveryLBFGS = 50;
d.maxEpisodes = [];
d.rngSeed = 42;
d.useGPU = [];
d.resumeIfPossible = true;
d.checkpointFile = '';
d.U_scale = 3.0; d.Tmin = 293.15; d.Tmax = 353.15;
d.makePlots = false;
d.initModelFile = ''; d.physTrue = struct();

fn = fieldnames(d);
for k = 1:numel(fn)
    if ~isfield(opts, fn{k}) || isempty(opts.(fn{k}))
        opts.(fn{k}) = d.(fn{k});
    end
end
assert(isfield(opts,'datasetFile') && isfield(opts,'outFile'), ...
    'opts.datasetFile and opts.outFile are required.');
if isempty(opts.checkpointFile)
    [p, n] = fileparts(opts.outFile);
    opts.checkpointFile = fullfile(p, [n '_cp.mat']);
end
if isempty(opts.useGPU)
    opts.useGPU = canUseGPU_local();
end
arch = lower(opts.arch);
assert(any(strcmp(arch, {'structured','single'})), 'Unknown arch %s', arch);

%% ---------------- nominal circuit parameters (Table 1 of the article) ----------------
R1 = 0.001488; C1 = 407.4; R2 = 0.001319; C2 = 45.94;
tau1 = R1*C1; tau2 = R2*C2;
Rohm_ref = 0.002275; beta_R = 1268; T_ref_ohm = 303;
Urev_T0 = 1.229; T_ref_u = 298.15; gamma_Urev = 0.9e-3;
phys = struct('R1',R1,'C1',C1,'R2',R2,'C2',C2,'tau1',tau1,'tau2',tau2, ...
    'Rohm_ref',Rohm_ref,'beta_R',beta_R,'T_ref_ohm',T_ref_ohm, ...
    'Urev_T0',Urev_T0,'T_ref_u',T_ref_u,'gamma_Urev',gamma_Urev);

physNominal = phys;      % saved in the model config (gates, evaluation)
pf_ = fieldnames(opts.physTrue);
for k_ = 1:numel(pf_), phys.(pf_{k_}) = opts.physTrue.(pf_{k_}); end   % residual/algebraic physics
rng(opts.rngSeed);
fprintf('\n=== train_cpinn | arch=%s | lambda_data=%g | %s ===\n', ...
    arch, opts.lambda_data, opts.outFile);
if opts.useGPU, gpuDevice([]); fprintf('Using GPU.\n'); else, fprintf('Using CPU.\n'); end

%% ---------------- load dataset ----------------
S = load(opts.datasetFile);
X_phys = S.X_phys; X_data = S.X_data; Y_data = S.Y_data;
N_colloc = double(S.N_colloc); data_stride = double(S.data_stride);
Tsim = double(S.Tsim);
hasClean = isfield(S,'Y_data_clean');
if isfield(S,'W_data'), W_all = S.W_data; else, W_all = ones(size(S.Y_data)); end
if hasClean, Y_clean = S.Y_data_clean; else, Y_clean = Y_data; end

numEpisodes = size(X_phys,1) / N_colloc;
assert(abs(numEpisodes-round(numEpisodes)) < 1e-9, 'X_phys size not a multiple of N_colloc.');
numEpisodes = round(numEpisodes);
N_data_per_ep = round(size(X_data,1) / numEpisodes);
if ~isempty(opts.maxEpisodes)
    numEpisodes = min(numEpisodes, opts.maxEpisodes);
end

tEp = cell(numEpisodes,1); IEp = tEp; TEp = tEp; UEp = tEp; UEpC = tEp; WEp = tEp;
Uc1_0_all = zeros(numEpisodes,1,'single'); Uc2_0_all = Uc1_0_all;
for e = 1:numEpisodes
    xd = X_phys((e-1)*N_colloc+(1:N_colloc), :);
    tEp{e} = single(xd(:,1)); IEp{e} = single(xd(:,2)); TEp{e} = single(xd(:,5));
    Uc1_0_all(e) = single(xd(1,3)); Uc2_0_all(e) = single(xd(1,4));
    id = (e-1)*N_data_per_ep + (1:N_data_per_ep);
    assert(abs(X_data(id(1),3) - Uc1_0_all(e)) < 1e-6, 'Uc1_0 mismatch ep %d', e);
    UEp{e}  = single(Y_data(id));
    UEpC{e} = single(Y_clean(id));
    WEp{e}  = single(W_all(id));
end
dataSampleIdx = 1:data_stride:N_colloc;
assert(numel(dataSampleIdx) == N_data_per_ep, 'data_stride/N_colloc mismatch.');

allI = cell2mat(IEp);
I_scale = max(abs(allI)); if I_scale <= 0, I_scale = 1; end
T_min = opts.Tmin; T_max = opts.Tmax;
Uc1_scale = max(max(1e-6, max(abs(Uc1_0_all))), single(max(allI)*R1));
Uc2_scale = max(max(1e-6, max(abs(Uc2_0_all))), single(max(allI)*R2));
U_scale = opts.U_scale;
Tw = Tsim;

fprintf('Episodes %d | N_colloc %d | N_data/ep %d | Tsim %.5f s | noisy labels: %d\n', ...
    numEpisodes, N_colloc, N_data_per_ep, Tsim, hasClean);

%% ---------------- config saved with the model ----------------
cfg = struct();
cfg.arch = arch;
cfg.datasetFile = opts.datasetFile; cfg.finalModelFile = opts.outFile;
cfg.checkpointFile = opts.checkpointFile;
cfg.numEpochsAdam = opts.numEpochsAdam; cfg.miniBatchEpisodes = opts.miniBatchEpisodes;
cfg.learnRateAdam = opts.learnRateAdam; cfg.gradClip = opts.gradClip;
cfg.useLBFGS = opts.useLBFGS; cfg.lbfgsEpisodes = opts.lbfgsEpisodes;
cfg.lbfgsMaxIter = opts.lbfgsMaxIter;
cfg.lambda_phys = opts.lambda_phys; cfg.lambda_alg = opts.lambda_alg;
cfg.lambda_data = opts.lambda_data;
cfg.stateHidden = opts.stateHidden; cfg.voltHidden = opts.voltHidden;
cfg.singleHidden = opts.singleHidden;
cfg.stateAct = opts.stateAct; cfg.voltAct = opts.voltAct; cfg.singleAct = opts.singleAct;
f = fieldnames(physNominal); for k = 1:numel(f), cfg.(f{k}) = physNominal.(f{k}); end
cfg.physTrue = opts.physTrue; cfg.initModelFile = opts.initModelFile;
cfg.Tw = Tw; cfg.Tsim = Tsim; cfg.I_scale = I_scale;
cfg.T_min = T_min; cfg.T_max = T_max;
cfg.Uc1_scale = Uc1_scale; cfg.Uc2_scale = Uc2_scale; cfg.U_scale = U_scale;
cfg.N_colloc = N_colloc; cfg.N_data_per_ep = N_data_per_ep; cfg.data_stride = data_stride;
cfg.numEpisodesUsed = numEpisodes; cfg.noisyLabels = hasClean;
if isfield(S,'noise_sigma_V'), cfg.noise_sigma_V = S.noise_sigma_V; end
cfg.rngSeed = opts.rngSeed;
cfg.signature = sprintf('%s|%s|ld=%g|%s|%s|%s|N=%d', arch, opts.datasetFile, ...
    opts.lambda_data, mat2str(opts.stateHidden), mat2str(opts.voltHidden), ...
    mat2str(opts.singleHidden), numEpisodes);
[~, initName_] = fileparts(opts.initModelFile);
cfg.signature = sprintf('%s|init=%s|pt=%s', cfg.signature, initName_, mat2str(cell2mat(struct2cell(opts.physTrue))));
trainingConfig = cfg;

%% ---------------- init or resume ----------------
startAdamEpoch = 1; adamIteration = 0; phase = 'adam'; bestLoss = inf;
timeOffset = 0;
if opts.resumeIfPossible && isfile(opts.checkpointFile)
    C = load(opts.checkpointFile);
    if ~isfield(C,'trainingConfig') || ~isfield(C.trainingConfig,'signature') || ...
            ~strcmp(sigNoPath(C.trainingConfig.signature), sigNoPath(cfg.signature))
        error(['Checkpoint %s belongs to a different run. Delete it or ' ...
               'choose another outFile.'], opts.checkpointFile);
    end
    params = C.params; bestParams = C.bestParams;
    avgGrad = C.avgGrad; avgSqGrad = C.avgSqGrad; hist = C.hist;
    startAdamEpoch = C.startAdamEpoch; adamIteration = C.adamIteration;
    phase = C.phase; bestLoss = C.bestLoss;
    if isfield(C,'elapsed_s'), timeOffset = C.elapsed_s; end
    if opts.useGPU, params = toGPU(params); bestParams = toGPU(bestParams);
        avgGrad = toGPU(avgGrad); avgSqGrad = toGPU(avgSqGrad); end
    fprintf('Resuming from checkpoint (phase=%s, next Adam epoch=%d)\n', phase, startAdamEpoch);
else
    params = struct();
    if strcmp(arch,'structured')
        params.state = initializeMLP(4, opts.stateHidden, 2, opts.useGPU);
        params.volt  = initializeMLP(5, opts.voltHidden, 1, opts.useGPU);
    else
        params.single = initializeMLP(5, opts.singleHidden, 3, opts.useGPU);
    end
    if ~isempty(opts.initModelFile)
        Mi = load(opts.initModelFile);
        if isfield(Mi,'params_to_save') && ~isempty(Mi.params_to_save), Pi = Mi.params_to_save; else, Pi = Mi.bestParams; end
        assert(isequal(fieldnames(Pi), fieldnames(params)), 'initModelFile has a different architecture');
        for ib_ = fieldnames(params).'
            for i_ = 1:numel(params.(ib_{1}).W)
                assert(isequal(size(Pi.(ib_{1}).W{i_}), size(params.(ib_{1}).W{i_})), 'initModelFile has different layer sizes');
            end
        end
        params = Pi; if opts.useGPU, params = toGPU(params); end
        fprintf('Warm start from %s\n', opts.initModelFile);
    end
    bestParams = params;
    avgGrad = zerosLike(params); avgSqGrad = zerosLike(params);
    hist = struct();
    hist.adam = struct('epoch',[],'totalLoss',[],'physLoss',[],'algLoss',[],'dataLoss',[],'rmse',[]);
    hist.lbfgs = struct('iter',[],'totalLoss',[],'physLoss',[],'algLoss',[],'dataLoss',[],'rmse',[]);
end
fprintf('Trainable parameters: %d\n', numel(packParams(params)));

L = struct('lambda_phys',opts.lambda_phys,'lambda_alg',opts.lambda_alg, ...
    'lambda_data',opts.lambda_data);
acts = struct('state',opts.stateAct,'volt',opts.voltAct,'single',opts.singleAct);
mbArgs = {tEp, IEp, TEp, UEp, UEpC, Uc1_0_all, Uc2_0_all, dataSampleIdx, ...
    Tsim, I_scale, T_min, T_max, Uc1_scale, Uc2_scale, opts.useGPU, WEp};

tStart = tic;
elapsed = @() timeOffset + toc(tStart);

%% ---------------- Phase 1: Adam ----------------
if strcmpi(phase,'adam')
    fprintf('--- Adam (%d epochs) ---\n', opts.numEpochsAdam);
    numBatches = ceil(numEpisodes / opts.miniBatchEpisodes);
    order = 1:numEpisodes;
    for epoch = startAdamEpoch:opts.numEpochsAdam
        order = order(randperm(numEpisodes));
        acc = zeros(1,5); nb = 0;
        isPrint = mod(epoch, opts.printEveryAdam) == 0 || epoch == 1;
        useDataNow = (opts.lambda_data > 0) || isPrint;
        for b = 1:numBatches
            adamIteration = adamIteration + 1;
            ids = order((b-1)*opts.miniBatchEpisodes+1 : min(b*opts.miniBatchEpisodes, numEpisodes));
            batch = buildMiniBatch(ids, mbArgs{:});
            [loss, grads, aux] = dlfeval(@modelLoss, params, batch, phys, Tw, Tsim, ...
                U_scale, L, acts, arch, useDataNow);
            gn = globalGradientNorm(grads);
            if gn > opts.gradClip
                grads = scaleStruct(grads, opts.gradClip/max(gn,1e-12));
            end
            [params, avgGrad, avgSqGrad] = adamUpdate(params, grads, avgGrad, ...
                avgSqGrad, adamIteration, opts.learnRateAdam);
            acc = acc + [g(loss) g(aux.L_phys) g(aux.L_alg) g(aux.L_data) g(aux.RMSE)];
            nb = nb + 1;
        end
        acc = acc / nb;
        hist.adam.epoch(end+1,1) = epoch;
        hist.adam.totalLoss(end+1,1) = acc(1); hist.adam.physLoss(end+1,1) = acc(2);
        hist.adam.algLoss(end+1,1) = acc(3);   hist.adam.dataLoss(end+1,1) = acc(4);
        hist.adam.rmse(end+1,1) = acc(5);
        if acc(1) < bestLoss, bestLoss = acc(1); bestParams = params; end
        if isPrint
            fprintf('Adam %5d/%5d | total %.4e | phys %.4e | alg %.4e | data %.4e | RMSE(clean) %.4e | %.0f s\n', ...
                epoch, opts.numEpochsAdam, acc, elapsed());
        end
        if mod(epoch, opts.checkpointEveryAdam) == 0 || epoch == opts.numEpochsAdam
            startAdamEpoch = epoch + 1;
            saveCP(opts.checkpointFile, params, bestParams, avgGrad, avgSqGrad, hist, ...
                startAdamEpoch, adamIteration, 'adam', bestLoss, trainingConfig, elapsed());
        end
    end
    phase = 'lbfgs'; startAdamEpoch = opts.numEpochsAdam + 1;
    saveCP(opts.checkpointFile, params, bestParams, avgGrad, avgSqGrad, hist, ...
        startAdamEpoch, adamIteration, phase, bestLoss, trainingConfig, elapsed());
end

%% ---------------- Phase 2: L-BFGS ----------------
if opts.useLBFGS && strcmpi(phase,'lbfgs')
    fprintf('--- L-BFGS (max %d it) ---\n', opts.lbfgsMaxIter);
    rng(opts.rngSeed + 1000);
    nL = min(opts.lbfgsEpisodes, numEpisodes);
    fullBatch = buildMiniBatch(randperm(numEpisodes, nL), mbArgs{:});
    useDataObj = opts.lambda_data > 0;

    ST = containers.Map();
    ST('s') = struct('hist',hist,'bestLoss',bestLoss,'bestParams',bestParams,'it',0);

    outFcn = @(theta, ov, state) lbfgsOut(theta, ov, state, ST, params, fullBatch, ...
        phys, Tw, Tsim, U_scale, L, acts, arch, opts, avgGrad, avgSqGrad, ...
        startAdamEpoch, adamIteration, trainingConfig, elapsed);
    objective = @(theta) objFun(theta, params, fullBatch, phys, Tw, Tsim, U_scale, ...
        L, acts, arch, useDataObj);
    fopt = optimoptions('fminunc','Algorithm','quasi-newton', ...
        'HessianApproximation','lbfgs','SpecifyObjectiveGradient',true, ...
        'Display','off','MaxIterations',opts.lbfgsMaxIter, ...
        'OptimalityTolerance',opts.lbfgsOptimalityTol, ...
        'StepTolerance',opts.lbfgsStepTol,'OutputFcn',outFcn);
    [thetaStar, ~, exitflag, output] = fminunc(objective, packParams(params), fopt);
    params = unpackParams(thetaStar, params);

    s = ST('s'); hist = s.hist; bestLoss = s.bestLoss; bestParams = s.bestParams;
    [loss, ~, aux] = dlfeval(@modelLoss, params, fullBatch, phys, Tw, Tsim, U_scale, ...
        L, acts, arch, true);
    if g(loss) < bestLoss, bestLoss = g(loss); bestParams = params; end
    hist.lbfgs.iter(end+1,1) = output.iterations;
    hist.lbfgs.totalLoss(end+1,1) = g(loss); hist.lbfgs.physLoss(end+1,1) = g(aux.L_phys);
    hist.lbfgs.algLoss(end+1,1) = g(aux.L_alg); hist.lbfgs.dataLoss(end+1,1) = g(aux.L_data);
    hist.lbfgs.rmse(end+1,1) = g(aux.RMSE);
    fprintf('L-BFGS done: exitflag %d | it %d | loss %.4e | RMSE(clean) %.4e\n', ...
        exitflag, output.iterations, g(loss), g(aux.RMSE));
    phase = 'done';
    saveCP(opts.checkpointFile, params, bestParams, avgGrad, avgSqGrad, hist, ...
        startAdamEpoch, adamIteration, phase, bestLoss, trainingConfig, elapsed());
end

%% ---------------- save final model ----------------
trainTime_s = elapsed();
params_to_save = gatherStruct(params);
params = params_to_save; bestParams = gatherStruct(bestParams);
save(opts.outFile, 'params_to_save','params','bestParams','hist', ...
    'trainingConfig','bestLoss','trainTime_s','-v7.3');
fprintf('Saved %s | best loss %.4e | training time %.1f min\n', ...
    opts.outFile, bestLoss, trainTime_s/60);

out = struct('outFile',opts.outFile,'bestLoss',bestLoss,'trainTime_s',trainTime_s);

if opts.makePlots
    figure('Color','w'); semilogy(hist.adam.epoch, hist.adam.totalLoss); grid on;
    xlabel('Adam epoch'); ylabel('Total loss'); title(opts.outFile,'Interpreter','none');
end
end

%% =====================================================================
%  Local functions
%% =====================================================================
function v = g(x), v = double(gather(extractdata(x))); end

function tf = canUseGPU_local()
tf = false;
try, tf = gpuDeviceCount > 0; catch, tf = false; end
end

function p = initializeMLP(inDim, hidden, outDim, useGPU)
dims = [inDim, hidden, outDim]; nL = numel(dims)-1;
p = struct(); p.W = cell(nL,1); p.b = cell(nL,1);
for i = 1:nL
    lim = sqrt(6/(dims(i)+dims(i+1)));
    W = single((rand(dims(i+1),dims(i))*2-1)*lim); b = zeros(dims(i+1),1,'single');
    if useGPU, W = gpuArray(W); b = gpuArray(b); end
    p.W{i} = dlarray(W); p.b{i} = dlarray(b);
end
end

function M = zerosLike(params)
M = params; br = fieldnames(params);
for ib = 1:numel(br)
    for i = 1:numel(params.(br{ib}).W)
        M.(br{ib}).W{i} = params.(br{ib}).W{i}*0;
        M.(br{ib}).b{i} = params.(br{ib}).b{i}*0;
    end
end
end

function P = toGPU(P)
br = fieldnames(P);
for ib = 1:numel(br)
    for i = 1:numel(P.(br{ib}).W)
        P.(br{ib}).W{i} = dlarray(gpuArray(extractdata(P.(br{ib}).W{i})));
        P.(br{ib}).b{i} = dlarray(gpuArray(extractdata(P.(br{ib}).b{i})));
    end
end
end

function P = gatherStruct(P)
br = fieldnames(P);
for ib = 1:numel(br)
    for i = 1:numel(P.(br{ib}).W)
        P.(br{ib}).W{i} = dlarray(gather(extractdata(P.(br{ib}).W{i})));
        P.(br{ib}).b{i} = dlarray(gather(extractdata(P.(br{ib}).b{i})));
    end
end
end

function batch = buildMiniBatch(ids, tEp, IEp, TEp, UEp, UEpC, Uc1_0_all, Uc2_0_all, ...
    dIdx, Tsim, I_scale, T_min, T_max, Uc1_scale, Uc2_scale, useGPU, WEp)
nEp = numel(ids); Np = numel(tEp{ids(1)}); Nd = numel(dIdx);
tM = zeros(Np,nEp,'single'); IM = tM; TM = tM; U10 = tM; U20 = tM;
UD = zeros(Nd,nEp,'single'); UDC = UD; WD = UD;
for k = 1:nEp
    e = ids(k);
    tM(:,k) = tEp{e}; IM(:,k) = IEp{e}; TM(:,k) = TEp{e};
    U10(:,k) = Uc1_0_all(e); U20(:,k) = Uc2_0_all(e);
    UD(:,k) = UEp{e}; UDC(:,k) = UEpC{e}; WD(:,k) = WEp{e};
end
tN = tM/single(Tsim); IN = IM/single(I_scale);
TN = 2*(TM-single(T_min))/single(T_max-T_min) - 1;
U10N = U10/single(Uc1_scale); U20N = U20/single(Uc2_scale);
A = {tM,IM,TM,tN,IN,TN,U10N,U20N};
D = {tN(dIdx,:), IN(dIdx,:), TN(dIdx,:), U10N(dIdx,:), U20N(dIdx,:), UD, UDC, WD};
if useGPU
    A = cellfun(@gpuArray, A, 'UniformOutput', false);
    D = cellfun(@gpuArray, D, 'UniformOutput', false);
end
batch = struct();
batch.t = dlarray(A{1},'CB'); batch.I = dlarray(A{2},'CB'); batch.T = dlarray(A{3},'CB');
batch.t_norm = dlarray(A{4},'CB'); batch.I_norm = dlarray(A{5},'CB');
batch.T_norm = dlarray(A{6},'CB');
batch.Uc1_0n = dlarray(A{7},'CB'); batch.Uc2_0n = dlarray(A{8},'CB');
batch.t_norm_d = dlarray(D{1},'CB'); batch.I_norm_d = dlarray(D{2},'CB');
batch.T_norm_d = dlarray(D{3},'CB');
batch.Uc1_0n_d = dlarray(D{4},'CB'); batch.Uc2_0n_d = dlarray(D{5},'CB');
batch.U_true_d = dlarray(D{6},'CB'); batch.U_clean_d = dlarray(D{7},'CB'); batch.W_d = dlarray(D{8},'CB');
batch.Uc1_scale = single(Uc1_scale); batch.Uc2_scale = single(Uc2_scale);
batch.Np = Np; batch.Nd = Nd; batch.nEp = nEp;
end

function [h1n, h2n, Un] = netForward(params, arch, acts, tn, In, U10n, U20n, Tn)
% returns normalised network outputs as row vectors
if strcmp(arch,'structured')
    yS = forwardMLP(params.state, featureRows(tn, In, U10n, U20n), acts.state);
    yV = forwardMLP(params.volt,  featureRows(tn, In, U10n, U20n, Tn), acts.volt);
    h1n = yS(1,:); h2n = yS(2,:); Un = yV(1,:);
else
    y = forwardMLP(params.single, featureRows(tn, In, U10n, U20n, Tn), acts.single);
    h1n = y(1,:); h2n = y(2,:); Un = y(3,:);
end
end

function [loss, grads, aux] = modelLoss(params, batch, phys, Tw, Tsim, U_scale, ...
    L, acts, arch, useDataNow)
Np = batch.Np; Nd = batch.Nd; nEp = batch.nEp;
tn = batch.t_norm;
[h1n, h2n, Un] = netForward(params, arch, acts, tn, batch.I_norm, ...
    batch.Uc1_0n, batch.Uc2_0n, batch.T_norm);
h1n = reshape(h1n, Np, nEp); h2n = reshape(h2n, Np, nEp);
U_direct = reshape(U_scale*Un, Np, nEp);

t = tn .* Tsim; I = batch.I; T = batch.T;
phi1 = expGate(t, phys.tau1, Tw); phi2 = expGate(t, phys.tau2, Tw);
Uc1 = batch.Uc1_0n*batch.Uc1_scale + phi1 .* (batch.Uc1_scale*h1n);
Uc2 = batch.Uc2_0n*batch.Uc2_scale + phi2 .* (batch.Uc2_scale*h2n);

dUc1 = dlgradient(sum(Uc1,'all'), tn, 'EnableHigherDerivatives', true) ./ Tsim;
dUc2 = dlgradient(sum(Uc2,'all'), tn, 'EnableHigherDerivatives', true) ./ Tsim;
r1 = dUc1 - (-(1/(phys.R1*phys.C1)).*Uc1 + (1/phys.C1).*I);
r2 = dUc2 - (-(1/(phys.R2*phys.C2)).*Uc2 + (1/phys.C2).*I);
L_phys = mean(r1.^2,'all') + mean(r2.^2,'all');

Urev = phys.Urev_T0 - phys.gamma_Urev .* (T - phys.T_ref_u);
Rohm = phys.Rohm_ref .* exp(phys.beta_R .* (1./T - 1./phys.T_ref_ohm));
L_alg = mean((U_direct - (Urev + Uc1 + Uc2 + I.*Rohm)).^2, 'all');

if useDataNow
    [~, ~, UnD] = netForward(params, arch, acts, batch.t_norm_d, batch.I_norm_d, ...
        batch.Uc1_0n_d, batch.Uc2_0n_d, batch.T_norm_d);
    U_d = reshape(U_scale*UnD, Nd, nEp);
    Wd_ = stripdims(batch.W_d);
    L_data = sum(Wd_ .* (U_d - batch.U_true_d).^2, 'all') ./ max(sum(Wd_, 'all'), 1);
    RMSE = sqrt(mean((U_d - batch.U_clean_d).^2, 'all'));
else
    L_data = dlarray(single(0)); RMSE = dlarray(single(0));
end
loss = L.lambda_phys*L_phys + L.lambda_alg*L_alg + L.lambda_data*L_data;
grads = dlgradient(loss, params);
aux = struct('L_phys',L_phys,'L_alg',L_alg,'L_data',L_data,'RMSE',RMSE);
end

function y = forwardMLP(p, x, act)
y = x;
for i = 1:numel(p.W)
    y = dlarray(stripdims(p.W{i})*stripdims(y) + stripdims(p.b{i}), 'CB');
    if i < numel(p.W)
        switch lower(act)
            case 'tanh', y = tanh(y);
            case 'gelu', y = 0.5.*y.*(1+erf(y./sqrt(2)));
            otherwise, error('Unknown activation %s', act);
        end
    end
end
end

function phi = expGate(t, tau, Tw)
phi = (1 - exp(-t./tau)) ./ max(1 - exp(-Tw/tau), 1e-8);
end

function x = featureRows(varargin)
rows = cell(nargin,1);
for k = 1:nargin, rows{k} = reshape(stripdims(varargin{k}),1,[]); end
x = cat(1, rows{:});
end

function n = globalGradientNorm(G)
n = 0; br = fieldnames(G);
for ib = 1:numel(br)
    for i = 1:numel(G.(br{ib}).W)
        n = n + sum(gather(extractdata(G.(br{ib}).W{i})).^2,'all') + ...
                sum(gather(extractdata(G.(br{ib}).b{i})).^2,'all');
    end
end
n = sqrt(double(n));
end

function G = scaleStruct(G, a)
br = fieldnames(G);
for ib = 1:numel(br)
    for i = 1:numel(G.(br{ib}).W)
        G.(br{ib}).W{i} = G.(br{ib}).W{i}.*a; G.(br{ib}).b{i} = G.(br{ib}).b{i}.*a;
    end
end
end

function [P, M, V] = adamUpdate(P, G, M, V, it, lr)
b1 = 0.9; b2 = 0.999; ep = 1e-8; br = fieldnames(P);
for ib = 1:numel(br)
    for i = 1:numel(P.(br{ib}).W)
        for f = {'W','b'}
            fl = f{1};
            gg = G.(br{ib}).(fl){i};
            M.(br{ib}).(fl){i} = b1*M.(br{ib}).(fl){i} + (1-b1)*gg;
            V.(br{ib}).(fl){i} = b2*V.(br{ib}).(fl){i} + (1-b2)*gg.^2;
            mh = M.(br{ib}).(fl){i}/(1-b1^it); vh = V.(br{ib}).(fl){i}/(1-b2^it);
            P.(br{ib}).(fl){i} = P.(br{ib}).(fl){i} - lr.*mh./(sqrt(vh)+ep);
        end
    end
end
end

function theta = packParams(P)
v = {}; br = fieldnames(P);
for ib = 1:numel(br)
    for i = 1:numel(P.(br{ib}).W)
        v{end+1} = gather(extractdata(P.(br{ib}).W{i}(:))); %#ok<AGROW>
        v{end+1} = gather(extractdata(P.(br{ib}).b{i}(:))); %#ok<AGROW>
    end
end
theta = double(cat(1, v{:}));
end

function P = unpackParams(theta, T)
P = T; ptr = 1; br = fieldnames(T);
for ib = 1:numel(br)
    for i = 1:numel(T.(br{ib}).W)
        for f = {'W','b'}
            fl = f{1};
            ref = extractdata(T.(br{ib}).(fl){i}); sz = size(ref); n = prod(sz);
            x = reshape(single(theta(ptr:ptr+n-1)), sz); ptr = ptr + n;
            if isa(ref,'gpuArray'), x = gpuArray(x); end
            P.(br{ib}).(fl){i} = dlarray(x);
        end
    end
end
end

function [f, gr] = objFun(theta, T, batch, phys, Tw, Tsim, U_scale, L, acts, arch, useData)
P = unpackParams(theta, T);
[loss, G] = dlfeval(@modelLoss, P, batch, phys, Tw, Tsim, U_scale, L, acts, arch, useData);
f = double(gather(extractdata(loss))); gr = packParams(G);
end

function stop = lbfgsOut(theta, ov, state, ST, T, batch, phys, Tw, Tsim, U_scale, ...
    L, acts, arch, opts, avgGrad, avgSqGrad, startAdamEpoch, adamIteration, cfg, elapsed)
stop = false;
if ~strcmp(state,'iter'), return; end
s = ST('s'); s.it = s.it + 1;
doPrint = mod(s.it, opts.printEveryLBFGS) == 0 || s.it == 1;
doCP = mod(s.it, opts.checkpointEveryLBFGS) == 0;
if doPrint || doCP
    P = unpackParams(theta, T);
    [loss, ~, aux] = dlfeval(@modelLoss, P, batch, phys, Tw, Tsim, U_scale, L, acts, arch, true);
    v = [g(loss) g(aux.L_phys) g(aux.L_alg) g(aux.L_data) g(aux.RMSE)];
    s.hist.lbfgs.iter(end+1,1) = ov.iteration;
    s.hist.lbfgs.totalLoss(end+1,1) = v(1); s.hist.lbfgs.physLoss(end+1,1) = v(2);
    s.hist.lbfgs.algLoss(end+1,1) = v(3);   s.hist.lbfgs.dataLoss(end+1,1) = v(4);
    s.hist.lbfgs.rmse(end+1,1) = v(5);
    if v(1) < s.bestLoss, s.bestLoss = v(1); s.bestParams = P; end
    if doPrint
        fprintf('LBFGS %4d | total %.4e | phys %.4e | alg %.4e | data %.4e | RMSE(clean) %.4e | %.0f s\n', ...
            ov.iteration, v, elapsed());
    end
    if doCP
        saveCP(opts.checkpointFile, P, s.bestParams, avgGrad, avgSqGrad, s.hist, ...
            startAdamEpoch, adamIteration, 'lbfgs', s.bestLoss, cfg, elapsed());
    end
end
ST('s') = s;
end

function saveCP(file, params, bestParams, avgGrad, avgSqGrad, hist, startAdamEpoch, ...
    adamIteration, phase, bestLoss, trainingConfig, elapsed_s) %#ok<INUSD>
params = gatherStruct(params); bestParams = gatherStruct(bestParams); %#ok<NASGU>
avgGrad = gatherStruct(avgGrad); avgSqGrad = gatherStruct(avgSqGrad); %#ok<NASGU>
save(file, 'params','bestParams','avgGrad','avgSqGrad','hist','startAdamEpoch', ...
    'adamIteration','phase','bestLoss','trainingConfig','elapsed_s','-v7.3');
end

function s = sigNoPath(s)
% compare run signatures without the dataset folder, so a checkpoint can be
% resumed after the data folder has been moved
s = regexprep(char(s), '^([^|]*)\|[^|]*[\\/]([^\\/|]+)\|', '$1|$2|', 'once');
end
