function info = make_noisy_dataset(inFile, outFile, sigma_V, seed)
%MAKE_NOISY_DATASET  Copy a CPINN dataset and add zero-mean Gaussian noise
%   (standard deviation sigma_V, in volts) to the labelled voltages Y_data.
%   Only the supervised data points are perturbed; collocation inputs,
%   initial states and the physics are untouched. The clean labels are kept
%   in Y_data_clean so that training/evaluation can report errors against
%   the true voltage.
%
%   info = make_noisy_dataset(inFile, outFile, sigma_V, seed)

if nargin < 4 || isempty(seed), seed = 2026; end
S = load(inFile);
rng(seed, 'twister');
if isfield(S, 'Y_data_clean')
    Yc = S.Y_data_clean;       % never stack noise on noise
else
    Yc = S.Y_data;
end
S.Y_data_clean = Yc;
S.Y_data = Yc + sigma_V * randn(size(Yc));
S.noise_sigma_V = sigma_V;
S.noise_seed = seed;
S.noise_sourceFile = inFile;
save(outFile, '-struct', 'S', '-v7.3');
realized = std(S.Y_data - Yc);
fprintf('Saved %s | sigma = %.4g V (realised %.4g V) on %d labels\n', ...
    outFile, sigma_V, realized, numel(Yc));
info = struct('outFile',outFile,'sigma_V',sigma_V,'realised_V',realized);
end
