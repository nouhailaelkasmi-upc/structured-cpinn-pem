function info = gen_dataset(alpha, outFile, opts)
%GEN_DATASET  Collocation dataset of the CPINN for a given alpha
%   (Ttrain = alpha*max(tau1,tau2)), labelled with the Simulink model PEM_EEC_3.
%   The episode design is drawn with rng(42), so the datasets of different alpha
%   values contain exactly the same (I, Uc1_0, Uc2_0, T) episodes and differ
%   only in the time window.
%
%   info = gen_dataset(alpha, outFile, opts)
%
%   opts (all optional):
%     N_colloc     500    collocation points per episode
%     data_stride  5      every data_stride-th point carries a labelled voltage
%     scale        1      fraction of episodes (e.g. 0.01 for a quick test)
%     modelDir     folder containing PEM_EEC_3.slx (default: <repo>/simulink)
%     mdl          'PEM_EEC_3'
%     chunk        200    episodes simulated per sim() call
%     useParsim    false  true -> parsim (needs Parallel Computing Toolbox)
%
%   Saved: X_phys [t I Uc1_0 Uc2_0 T] at every collocation point, X_data and
%   Y_data (labelled points), episode_table, Tsim, N_colloc, data_stride, ...

if nargin < 3, opts = struct(); end
def = struct('N_colloc',500,'data_stride',5,'scale',1,'modelDir','', ...
    'mdl','PEM_EEC_3','chunk',200,'useParsim',false,'fastRestart',true);
f = fieldnames(def);
for k = 1:numel(f)
    if ~isfield(opts,f{k}) || isempty(opts.(f{k})), opts.(f{k}) = def.(f{k}); end
end
if isempty(opts.modelDir)
    opts.modelDir = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'simulink');
end
addpath(opts.modelDir);
mdl = opts.mdl;

rng(42);

%% ---------------- nominal circuit parameters ----------
R1 = 0.001488; C1 = 407.4; R2 = 0.001319; C2 = 45.94;
Rohm_ref = 0.002275; beta = 1268; Tref_ohm = 303;
T0 = 298.15; gamma = 0.9e-3; Urev_T0 = 1.229;
modelVars = struct('R1',R1,'C1',C1,'R2',R2,'C2',C2,'Rohm_ref',Rohm_ref, ...
    'beta',beta,'beta_R',beta,'Tref_ohm',Tref_ohm,'T0',T0,'gamma',gamma, ...
    'Urev_T0',Urev_T0);
fv = fieldnames(modelVars);
for k = 1:numel(fv), assignin('base', fv{k}, modelVars.(fv{k})); end

Tsim = alpha * max(R1*C1, R2*C2);
I_min = 0; I_max = 192; T_min = 293.15; T_max = 353.15;
Uc1_max = I_max*R1; Uc2_max = I_max*R2;

N_colloc = opts.N_colloc; data_stride = opts.data_stride;
s = linspace(0,1,N_colloc).';
t_query = (s.^2.5) * Tsim;

sc = opts.scale;
nEpisodes_global = max(1, round(900*sc));
nBase_localT = max(2, round(180*sc));  T_offsets_local = [-8 -6 -4 -2 -1 0 1 2 4 6 8];
nBase_sweepT = max(1, round(140*sc));  T_offsets_sweep = [-15 -10 -6 -3 0 3 6 10 15];
nBase_sweepI = max(1, round(140*sc));  I_factors_sweep = [0 0.05 0.10 0.20 0.35 0.50 0.65 0.80 0.90 1.00];
nEpisodes_qss = max(1, round(500*sc));
nEpisodes_edge = max(1, round(240*sc));
nEpisodes_localT = nBase_localT*numel(T_offsets_local);
nEpisodes_sweepT = nBase_sweepT*numel(T_offsets_sweep);
nEpisodes_sweepI = nBase_sweepI*numel(I_factors_sweep);
nEpisodes = nEpisodes_global + nEpisodes_localT + nEpisodes_sweepT + ...
    nEpisodes_sweepI + nEpisodes_qss + nEpisodes_edge;

fprintf('gen_dataset: alpha=%g | Tsim=%.6f s | %d episodes | N_colloc=%d\n', ...
    alpha, Tsim, nEpisodes, N_colloc);

%% ---------------- episode design (six blocks) ----------
spec = zeros(0,6);   % [I, Uc1_0, Uc2_0, T, blockCode, group]
blockNames = ["global","local_T_neighbor","constI_T_sweep","constT_I_sweep", ...
    "quasi_steady","edge_corner"];
clampf = @(x,lo,hi) min(max(x,lo),hi);

% 1) global LHS
L = lhsdesign(nEpisodes_global,4,'criterion','maximin','iterations',60);
spec = [spec; I_min+L(:,1)*(I_max-I_min), L(:,2)*Uc1_max, L(:,3)*Uc2_max, ...
    T_min+L(:,4)*(T_max-T_min), ones(nEpisodes_global,1), zeros(nEpisodes_global,1)];

% 2) local temperature neighbours
nR = floor(nBase_localT/2); nC = nBase_localT - nR;
Lr = lhsdesign(nR,4,'criterion','maximin','iterations',60);
Lc = lhsdesign(nC,2,'criterion','maximin','iterations',60);
I_c = I_min + Lc(:,1)*(I_max-I_min); T_c = T_min + Lc(:,2)*(T_max-T_min);
U1_c = clampf(I_c.*R1.*(0.85+0.30*rand(nC,1)), 0, Uc1_max);
U2_c = clampf(I_c.*R2.*(0.85+0.30*rand(nC,1)), 0, Uc2_max);
base = [I_min+Lr(:,1)*(I_max-I_min), Lr(:,2)*Uc1_max, Lr(:,3)*Uc2_max, T_min+Lr(:,4)*(T_max-T_min);
        I_c, U1_c, U2_c, T_c];
for gI = 1:nBase_localT
    for j = 1:numel(T_offsets_local)
        spec(end+1,:) = [base(gI,1:3), clampf(base(gI,4)+T_offsets_local(j),T_min,T_max), 2, gI]; %#ok<AGROW>
    end
end

% 3) constant-current temperature sweeps
L = lhsdesign(nBase_sweepT,4,'criterion','maximin','iterations',60);
for gI = 1:nBase_sweepT
    Ib = I_min+L(gI,1)*(I_max-I_min); Tb = T_min+L(gI,4)*(T_max-T_min);
    for j = 1:numel(T_offsets_sweep)
        spec(end+1,:) = [Ib, L(gI,2)*Uc1_max, L(gI,3)*Uc2_max, ...
            clampf(Tb+T_offsets_sweep(j),T_min,T_max), 3, gI]; %#ok<AGROW>
    end
end

% 4) constant-temperature current sweeps
L = lhsdesign(nBase_sweepI,3,'criterion','maximin','iterations',60);
for gI = 1:nBase_sweepI
    for j = 1:numel(I_factors_sweep)
        spec(end+1,:) = [I_factors_sweep(j)*I_max, L(gI,2)*Uc1_max, L(gI,3)*Uc2_max, ...
            T_min+L(gI,1)*(T_max-T_min), 4, gI]; %#ok<AGROW>
    end
end

% 5) quasi-steady-state
L = lhsdesign(nEpisodes_qss,2,'criterion','maximin','iterations',60);
for k = 1:nEpisodes_qss
    Ik = I_min+L(k,1)*(I_max-I_min); Tk = T_min+L(k,2)*(T_max-T_min);
    u1 = clampf(Ik*R1*(0.95+0.10*rand),0,Uc1_max);
    u2 = clampf(Ik*R2*(0.95+0.10*rand),0,Uc2_max);
    spec(end+1,:) = [Ik, u1, u2, Tk, 5, 0]; %#ok<AGROW>
end

% 6) edges / corners
I_edge = [0 0.02 0.05 0.10 0.90 0.95 0.98 1.00]*I_max;
T_edge = [T_min, T_min+2, T_min+5, T0, T_max-5, T_max-2, T_max];
nRep = ceil(nEpisodes_edge/(numel(I_edge)*numel(T_edge)));
cnt = 0;
for i1 = 1:numel(I_edge)
    for i2 = 1:numel(T_edge)
        for r = 1:nRep
            if cnt >= nEpisodes_edge, break; end
            cnt = cnt + 1;
            Ik = I_edge(i1);
            if rand < 0.5
                u1 = 0.05*rand*Uc1_max; u2 = 0.05*rand*Uc2_max;
            else
                u1 = Ik*R1*(0.80+0.40*rand); u2 = Ik*R2*(0.80+0.40*rand);
            end
            spec(end+1,:) = [Ik, clampf(u1,0,Uc1_max), clampf(u2,0,Uc2_max), T_edge(i2), 6, 0]; %#ok<AGROW>
        end
    end
end
assert(size(spec,1) == nEpisodes, 'Episode count mismatch.');

%% ---------------- simulate ----------------
load_system(mdl);
tStart = tic;
Ucell_all = nan(N_colloc, nEpisodes);
ok = false(nEpisodes,1);
for c0 = 1:opts.chunk:nEpisodes
    ids = c0:min(c0+opts.chunk-1, nEpisodes);
    in = repmat(Simulink.SimulationInput(mdl), numel(ids), 1);
    for q = 1:numel(ids)
        e = ids(q);
        x = Simulink.SimulationInput(mdl);
        for k = 1:numel(fv), x = x.setVariable(fv{k}, modelVars.(fv{k})); end
        x = x.setVariable('Uc1_0', spec(e,2));
        x = x.setVariable('Uc2_0', spec(e,3));
        x = x.setVariable('i_sig', timeseries(spec(e,1)*ones(size(t_query)), t_query));
        x = x.setVariable('Tcell', timeseries(spec(e,4)*ones(size(t_query)), t_query));
        x = x.setVariable('t_query', t_query);
        x = x.setModelParameter('StopTime', num2str(Tsim,17), ...
            'ReturnWorkspaceOutputs','on', 'OutputOption','SpecifiedOutputTimes', ...
            'OutputTimes','t_query');
        in(q) = x;
    end
    if opts.useParsim
        out = parsim(in, 'ShowProgress','off', 'StopOnError','off', ...
            'TransferBaseWorkspaceVariables','on', 'UseFastRestart', onoff(opts.fastRestart));
    else
        out = sim(in, 'ShowProgress','off', 'StopOnError','off', ...
            'UseFastRestart', onoff(opts.fastRestart));
    end
    for q = 1:numel(ids)
        e = ids(q);
        try
            if ~isempty(out(q).ErrorMessage), error(out(q).ErrorMessage); end
            U = out(q).get('Ucell');
            Ucell_all(:,e) = interp1(U.time(:), U.signals.values(:), t_query, 'pchip', 'extrap');
            ok(e) = true;
        catch ME
            warning('Episode %d failed: %s', e, ME.message);
        end
    end
    fprintf('  simulated %d / %d episodes (%.0f s)\n', ids(end), nEpisodes, toc(tStart));
end
simTime_s = toc(tStart);

%% ---------------- assemble ----------
keep = find(ok);
nK = numel(keep);
idxD = 1:data_stride:N_colloc; Nd = numel(idxD);
X_phys = zeros(nK*N_colloc,5); X_data = zeros(nK*Nd,5); Y_data = zeros(nK*Nd,1);
for q = 1:nK
    e = keep(q);
    Xe = [t_query, repmat(spec(e,[1 2 3 4]), N_colloc, 1)];
    X_phys((q-1)*N_colloc+(1:N_colloc),:) = Xe;
    X_data((q-1)*Nd+(1:Nd),:) = Xe(idxD,:);
    Y_data((q-1)*Nd+(1:Nd)) = Ucell_all(idxD,e);
end
episode_table = table((1:nK).', blockNames(spec(keep,5)).', spec(keep,1), spec(keep,2), ...
    spec(keep,3), spec(keep,4), spec(keep,6), 'VariableNames', ...
    {'episode_id','block_type','I_A','Uc1_0_V','Uc2_0_V','Tcell_K','group_id'});

save(outFile, 'X_phys','X_data','Y_data','episode_table','mdl','Tsim','alpha', ...
    'R1','C1','R2','C2','Rohm_ref','T0','gamma','Urev_T0', ...
    'I_min','I_max','T_min','T_max','Uc1_max','Uc2_max','N_colloc','data_stride', ...
    'nEpisodes','nEpisodes_global','nEpisodes_localT','nEpisodes_sweepT', ...
    'nEpisodes_sweepI','nEpisodes_qss','nEpisodes_edge','nBase_localT', ...
    'T_offsets_local','nBase_sweepT','T_offsets_sweep','nBase_sweepI', ...
    'I_factors_sweep','simTime_s','-v7.3');
fprintf('Saved %s | %d/%d episodes OK | %.1f min\n', outFile, nK, nEpisodes, simTime_s/60);
info = struct('outFile',outFile,'nOK',nK,'nEpisodes',nEpisodes,'simTime_s',simTime_s);
end

function s = onoff(tf)
if tf, s = 'on'; else, s = 'off'; end
end
