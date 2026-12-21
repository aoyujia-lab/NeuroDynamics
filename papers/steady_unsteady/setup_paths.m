function setup_paths()
% Add only source folders. Workstation simulations have their own setup.
root = fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'config'),fullfile(root,'funcs'),fullfile(root,'preprocessing'));
for i = 1:7
    folder = fullfile(root,sprintf('figure%d',i));
    addpath(folder,fullfile(folder,'helpers'));
end
end

