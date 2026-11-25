function info = make_mismatch_dataset(inFile, outFile, physTrue, sigma_V, labelFrac, seed)
%MAKE_MISMATCH_DATASET  Copy a CPINN dataset and replace the labelled voltages by those of an
%   AGED plant (parameters physTrue), with Gaussian noise and, optionally, scarce labels.
%
%   info = make_mismatch_dataset(inFile, outFile, physTrue, sigma_V, labelFrac, seed)
%
%   physTrue   struct with any of R1, C1, R2, C2, Rohm_ref (others keep the nominal value)
%   sigma_V    noise standard deviation in volts (e.g. 5e-3)
%   labelFrac  fraction of the EPISODES that keep their labels (1 = all, 0.05 = 5 %); the other
%              episodes still carry collocation points (residuals) but no labelled voltage
%
%   The labels are the exact solution of the aged circuit at the labelled points (identical to the
%   Simulink model to 3e-7 V). Y_data_clean keeps the noise-free aged voltage; W_data is the label
%   mask used by train_cpinn (0 = unlabelled). Collocation inputs, initial states and the physics
%   used in the residuals are untouched (nominal), so the residuals and the labels disagree.

if nargin < 4 || isempty(sigma_V), sigma_V = 5e-3; end
if nargin < 5 || isempty(labelFrac), labelFrac = 1; end
if nargin < 6 || isempty(seed), seed = 2026; end
S = load(inFile);
p = struct('R1',0.001488,'C1',407.4,'R2',0.001319,'C2',45.94,'Rohm_ref',0.002275, ...
    'beta',1268,'Tref_ohm',303,'Urev_T0',1.229,'T0',298.15,'gamma',0.9e-3);
pa = p; f = fieldnames(physTrue); for k = 1:numel(f), pa.(f{k}) = physTrue.(f{k}); end

X = S.X_data;      % columns [t, I, Uc1_0, Uc2_0, T]
Yn = labels(X, p); Ya = labels(X, pa);
fprintf('check: nominal analytic vs stored labels, max |diff| = %.3g V\n', max(abs(Yn - S.Y_data(:))));

rng(seed, 'twister');
N = size(S.X_phys,1) / double(S.N_colloc); nd = round(size(X,1)/N);
keep = false(N,1); keep(randperm(N, max(1, round(labelFrac*N)))) = true;
W = repelem(double(keep), nd);

S.Y_data_clean = reshape(Ya, size(S.Y_data));
S.Y_data = reshape(Ya + sigma_V*randn(size(Ya)), size(S.Y_data));
S.W_data = reshape(W, size(S.Y_data));
S.noise_sigma_V = sigma_V; S.noise_seed = seed; S.mismatch = pa; S.labelFrac = labelFrac;
S.noise_sourceFile = inFile;
save(outFile, '-struct', 'S', '-v7.3');
fprintf('Saved %s | sigma %.3g V | labelled episodes %d of %d | mean |Y_aged - Y_nominal| = %.3g V\n', ...
    outFile, sigma_V, nnz(keep), N, mean(abs(Ya - Yn)));
info = struct('outFile',outFile,'labelledEpisodes',nnz(keep),'episodes',N);
end

function Y = labels(X, p)
t = X(:,1); I = X(:,2); u1 = X(:,3); u2 = X(:,4); T = X(:,5);
tau1 = p.R1*p.C1; tau2 = p.R2*p.C2;
a1 = I*p.R1 + (u1 - I*p.R1).*exp(-t/tau1);
a2 = I*p.R2 + (u2 - I*p.R2).*exp(-t/tau2);
Y = p.Urev_T0 - p.gamma*(T - p.T0) + I.*p.Rohm_ref.*exp(p.beta*(1./T - 1/p.Tref_ohm)) + a1 + a2;
end
