function J = model_list()
%MODEL_LIST  Every trained network of the study with the options that produce it.
%   J(k).name     model file name in models/ (without .mat)
%   J(k).dataset  dataset file name in data/
%   J(k).opts     options passed to train_cpinn (datasetFile/outFile are added by the caller)
%   J(k).group    study the model belongs to
w128 = [128 128 128];
J = struct('name',{},'dataset',{},'opts',{},'group',{});

% training-window length (physics only, 3x128)
for a = [1 2 5 10]
    J(end+1) = job(sprintf('a%d_3x128_seed42', a), sprintf('dataset_alpha%d.mat', a), ...
        struct('stateHidden',w128,'voltHidden',w128), 'alpha'); %#ok<AGROW>
end
% structured versus single network
J(end+1) = job('a5_single_3x128', 'dataset_alpha5.mat', struct('arch','single','singleHidden',w128), 'architecture');
J(end+1) = job('a5_single_3x183', 'dataset_alpha5.mat', struct('arch','single','singleHidden',[183 183 183]), 'architecture');
% supervised data term with clean and noisy labels (residuals active)
J(end+1) = job('a5_data_clean', 'dataset_alpha5.mat', struct('lambda_data',1), 'data');
for mV = [1 5 10]
    J(end+1) = job(sprintf('a5_data_noise%dmV',mV), sprintf('dataset_alpha5_noise%dmV.mat',mV), ...
        struct('lambda_data',1), 'data'); %#ok<AGROW>
end
% without the dynamic residuals: data only, and data + algebraic relation
J(end+1) = job('a5_dataonly_clean', 'dataset_alpha5.mat', struct('lambda_phys',0,'lambda_alg',0,'lambda_data',1), 'noresidual');
for mV = [5 10]
    J(end+1) = job(sprintf('a5_dataonly_noise%dmV',mV), sprintf('dataset_alpha5_noise%dmV.mat',mV), ...
        struct('lambda_phys',0,'lambda_alg',0,'lambda_data',1), 'noresidual'); %#ok<AGROW>
end
J(end+1) = job('a5_dataalg_clean', 'dataset_alpha5.mat', struct('lambda_phys',0,'lambda_alg',1,'lambda_data',1), 'noresidual');
for mV = [1 5 10]
    J(end+1) = job(sprintf('a5_dataalg_noise%dmV',mV), sprintf('dataset_alpha5_noise%dmV.mat',mV), ...
        struct('lambda_phys',0,'lambda_alg',1,'lambda_data',1), 'noresidual'); %#ok<AGROW>
end
% network size and seed (physics only); 3x128 seed 42 is a5_3x128_seed42 above
for L = [2 3 4]
    for W = [32 64 128]
        seeds = 42; if L == 3, seeds = [42 7 123]; end
        for sd = seeds
            if L == 3 && W == 128 && sd == 42, continue; end
            J(end+1) = job(sprintf('a5_%dx%d_seed%d',L,W,sd), 'dataset_alpha5.mat', ...
                struct('stateHidden',W*ones(1,L),'voltHidden',W*ones(1,L),'rngSeed',sd), 'size'); %#ok<AGROW>
        end
    end
end
end

function j = job(name, dataset, opts, group)
if ~isfield(opts,'arch'), opts.arch = 'structured'; end
j = struct('name',name,'dataset',dataset,'opts',opts,'group',group);
end
