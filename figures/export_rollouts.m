%% EXPORT_ROLLOUTS  Rollout trajectories behind the figures (no training, a few minutes).
%  Writes figures/rollouts.mat (same random cases as eval_cpinn) and figures/episode_table_alpha5.csv.
%  Then run:  python figures/make_figures.py
clear; clc;
here = fileparts(mfilename('fullpath')); root = fileparts(here);
addpath(root); P = cpinn_setup();
m = @(n) fullfile(P.models, [n '.mat']);
models = struct( ...
  'main',  m('a5_3x64_seed42'), ...        % main model
  'a5',    m('a5_3x128_seed42'), ...       % 3x128 reference of the window-length, architecture and data studies
  'a1',    m('a1_3x128_seed42'), ...
  'a2',    m('a2_3x128_seed42'), ...
  'a10',   m('a10_3x128_seed42'), ...
  'single',m('a5_single_3x128'), ...
  'n10',   m('a5_data_noise10mV'));
nm = fieldnames(models); net = struct();
for k = 1:numel(nm), net.(nm{k}) = loadNet(load(models.(nm{k}))); end
out = struct();

% ---------- scenario cases (identical seeds to eval_cpinn) ----------
SC = struct('id',{'S1','S2','S3','S4','S5'}, ...
    'Twf',{1, 1/20, NaN, 1, 2}, 'Npts',{800, 400, 120, 800, 1600}, ...
    'type',{'inrange','inrange','smooth60','ood','long'});
jobs = { 'S1','C',{'main','a5','single','a1','n10'};
         'S3','C',{'main'};
         'S4','C',{'main'};
         'S5','single',{'main','a5','a1','a10'} };
for j = 1:size(jobs,1)
    sIdx = find(strcmp({SC.id}, jobs{j,1})); sc = SC(sIdx);
    vIdx = find(strcmp({'A','B','C','single'}, jobs{j,2})); if sIdx == 5, vIdx = 1; end
    for m = jobs{j,3}
        n = net.(m{1});
        if isnan(sc.Twf), sc.Tw = 0.1; else, sc.Tw = sc.Twf*n.Ttrain; end
        if sIdx == 5, sc.H = 1; elseif sIdx == 3, sc.H = 606; else, sc.H = round(100*n.phys.tau1/sc.Tw); end
        rng(10000*sIdx + 100*vIdx + 1, 'twister');
        cs = makeCase(sc, jobs{j,2}, n.I_scale, n.T_min, n.T_max, n);
        tr = truthAnalytic(n, cs); pr = rollout(n, cs);
        t = reshape((0:cs.H-1)*cs.Tw + cs.t_local, [], 1);
        key = sprintf('%s_%s', jobs{j,1}, m{1});
        out.(key) = struct('t',t,'I',repelem(cs.I_seq,cs.Npts),'T',repelem(cs.T_seq,cs.Npts), ...
            'Utrue',tr.U,'Upred',pr.U,'Uc1true',tr.Uc1,'Uc1pred',pr.Uc1, ...
            'Uc2true',tr.Uc2,'Uc2pred',pr.Uc2,'Tw',cs.Tw,'Ttrain',n.Ttrain);
        fprintf('%s  RMSE %.3g mV\n', key, 1e3*sqrt(mean((tr.U-pr.U).^2)));
    end
end

% ---------- common benchmark, rollout r = 1 ----------
for m = {'a1','a2','a5','a10'}
    n = net.(m{1}); p = n.phys;
    Dseg = 10*p.tau1; nSeg = 10; dtE = 1e-3;
    nWin = ceil(Dseg/n.Ttrain - 1e-4); Tw = Dseg/nWin;
    rng(990001, 'twister');
    Tlo = n.T_min + 0.05*(n.T_max-n.T_min); Thi = n.T_max - 0.05*(n.T_max-n.T_min);
    Iseg = n.I_scale*(0.05 + 0.90*rand(nSeg,1)); Tseg = Tlo + (Thi-Tlo)*rand(nSeg,1);
    u1 = rand*n.I_scale*p.R1; u2 = rand*n.I_scale*p.R2;
    tg = (0:dtE:nSeg*Dseg - dtE/2).'; Ut = zeros(size(tg)); Up = Ut; v1 = u1; v2 = u2;
    for s = 1:nSeg
        t0 = (s-1)*Dseg; idx = find(tg >= t0-1e-12 & tg < t0+Dseg-1e-12); tl = tg(idx)-t0; I = Iseg(s);
        Ut(idx) = UrevRohm(p,Tseg(s),I) + I*p.R1+(v1-I*p.R1)*exp(-tl/p.tau1) + I*p.R2+(v2-I*p.R2)*exp(-tl/p.tau2);
        v1 = I*p.R1+(v1-I*p.R1)*exp(-Dseg/p.tau1); v2 = I*p.R2+(v2-I*p.R2)*exp(-Dseg/p.tau2);
        for w = 1:nWin
            tw0 = t0 + (w-1)*Tw; id = find(tg >= tw0-1e-12 & tg < tw0+Tw-1e-12);
            [a1,a2,aU] = cpinnWindow(n, [tg(id)-tw0; Tw], I, Tseg(s), u1, u2);
            Up(id) = aU(1:end-1); u1 = a1(end); u2 = a2(end);
        end
    end
    out.(['CB_' m{1}]) = struct('t',tg,'Utrue',Ut,'Upred',Up,'Tw',Tw,'Iseg',Iseg,'Tseg',Tseg,'Dseg',Dseg);
end
% gates for the figure of the hard initial condition
for m = {'a1','a5'}
    n = net.(m{1}); t = linspace(0,n.Ttrain,400).';
    out.(['gate_' m{1}]) = struct('t',t, ...
        'g1',(1-exp(-t/n.phys.tau1))/(1-exp(-n.Ttrain/n.phys.tau1)), ...
        'g2',(1-exp(-t/n.phys.tau2))/(1-exp(-n.Ttrain/n.phys.tau2)));
end
save(fullfile(here,'rollouts.mat'), '-struct', 'out', '-v7');
D = load(fullfile(P.data,'dataset_alpha5.mat'), 'episode_table');
writetable(D.episode_table, fullfile(here,'episode_table_alpha5.csv'));
fprintf('saved rollouts.mat and episode_table_alpha5.csv\n');

%% ===================================================================
function net = loadNet(M)
if isfield(M,'params_to_save') && ~isempty(M.params_to_save), P = M.params_to_save;
elseif isfield(M,'bestParams'), P = M.bestParams; else, P = M.params; end
c = M.trainingConfig; net = struct();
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
net.stateAct = 'tanh'; net.voltAct = 'gelu'; net.singleAct = 'tanh';
if isfield(c,'stateAct'), net.stateAct = char(c.stateAct); end
if isfield(c,'voltAct'),  net.voltAct  = char(c.voltAct);  end
if isfield(c,'singleAct'), net.singleAct = char(c.singleAct); end
ph = struct('R1',c.R1,'C1',c.C1,'R2',c.R2,'C2',c.C2,'Rohm_ref',c.Rohm_ref, ...
    'Urev_T0',c.Urev_T0,'T0',c.T_ref_u,'gamma',c.gamma_Urev,'Tref_ohm',c.T_ref_ohm);
if isfield(c,'beta_R'), ph.beta = c.beta_R; else, ph.beta = 1268; end
f = fieldnames(ph); for k = 1:numel(f), ph.(f{k}) = double(ph.(f{k})); end
ph.tau1 = ph.R1*ph.C1; ph.tau2 = ph.R2*ph.C2; net.phys = ph;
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
seq = zeros(H,1); k0 = 1; put = @(s) s(:);
s1 = y1*ones(Lw(1),1); seq(k0:k0+Lw(1)-1) = s1; k0 = k0+Lw(1);
s2 = put(linspace(s1(end), r1, Lw(2))); seq(k0:k0+Lw(2)-1) = s2; k0 = k0+Lw(2);
s3 = s2(end)*ones(Lw(3),1); seq(k0:k0+Lw(3)-1) = s3; k0 = k0+Lw(3);
tt = put(linspace(0, dur(4), Lw(4)));
s4 = s3(end) + (sMax-s3(end))*sin(2*pi*nCyc*tt/dur(4)); seq(k0:k0+Lw(4)-1) = s4; k0 = k0+Lw(4);
s5 = s4(end)*ones(Lw(5),1); seq(k0:k0+Lw(5)-1) = s5; k0 = k0+Lw(5);
s6 = put(linspace(s5(end), r2, Lw(6))); seq(k0:k0+Lw(6)-1) = s6; k0 = k0+Lw(6);
seq(k0:k0+Lw(7)-1) = s6(end);
end
function pr = rollout(net, cs)
N = cs.Npts; H = cs.H; pr = struct('U',zeros(N*H,1),'Uc1',zeros(N*H,1),'Uc2',zeros(N*H,1));
u1 = cs.Uc1_init; u2 = cs.Uc2_init;
for k = 1:H
    [a1, a2, aU] = cpinnWindow(net, cs.t_local, cs.I_seq(k), cs.T_seq(k), u1, u2);
    id = (k-1)*N + (1:N); pr.U(id) = aU; pr.Uc1(id) = a1; pr.Uc2(id) = a2;
    u1 = a1(end); u2 = a2(end);
end
end
function tr = truthAnalytic(net, cs)
p = net.phys; N = cs.Npts; H = cs.H; t = cs.t_local;
tr = struct('U',zeros(N*H,1),'Uc1',zeros(N*H,1),'Uc2',zeros(N*H,1));
u1 = cs.Uc1_init; u2 = cs.Uc2_init;
for k = 1:H
    I = cs.I_seq(k); T = cs.T_seq(k);
    a1 = I*p.R1 + (u1 - I*p.R1)*exp(-t/p.tau1); a2 = I*p.R2 + (u2 - I*p.R2)*exp(-t/p.tau2);
    id = (k-1)*N + (1:N);
    tr.Uc1(id) = a1; tr.Uc2(id) = a2; tr.U(id) = UrevRohm(p, T, I) + a1 + a2;
    u1 = a1(end); u2 = a2(end);
end
end
function U0 = UrevRohm(p, T, I)
U0 = p.Urev_T0 - p.gamma*(T - p.T0) + I*p.Rohm_ref*exp(p.beta*(1/T - 1/p.Tref_ohm));
end
