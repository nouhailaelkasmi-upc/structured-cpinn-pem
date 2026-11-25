function P = cpinn_setup()
%CPINN_SETUP  Add the source folders to the MATLAB path and return the repository folders.
%
%   P = cpinn_setup()   ->  P.root, P.src, P.data, P.models, P.results, P.simulink
root = fileparts(mfilename('fullpath'));
P = struct('root', root, 'src', fullfile(root,'src'), 'data', fullfile(root,'data'), ...
    'models', fullfile(root,'models'), 'results', fullfile(root,'results'), ...
    'simulink', fullfile(root,'simulink'));
addpath(P.src, P.simulink);
for f = {'data','models','results'}
    if ~isfolder(P.(f{1})), mkdir(P.(f{1})); end
end
end
