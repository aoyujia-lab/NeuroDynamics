function [P, paths, options] = figure5_setup(varargin)
% Figure data and statistics live separately from the figure assets.
if isempty(varargin)
    options = struct();
elseif numel(varargin) == 1 && isstruct(varargin{1})
    options = varargin{1};
elseif mod(numel(varargin), 2) == 0
    options = struct();
    for k = 1:2:numel(varargin)
        options.(char(varargin{k})) = varargin{k+1};
    end
else
    error('Pass Figure 5 options as a struct or Name=Value pairs.');
end
P=figure_setup();
analysis_root = project_location('STEADY_UNSTEADY_ANALYSIS_ROOT',P.results.figure_data);
defaults = struct('OutputRoot',analysis_root, ...
    'PanelRoot','','Plot',true,'PlotsOnly',false,'Tasks',"export",'Permutations',10000, ...
    'Workers',0,'Heatmaps',false,'AlphaSweep',false);
assert(all(ismember(fieldnames(options),fieldnames(defaults))), 'Unknown Figure 5 option.');
for name = string(fieldnames(defaults))'
    if ~isfield(options,name), options.(name)=defaults.(name); end
end
validateattributes(options.Permutations,{'numeric'},{'scalar','integer','positive'});
validateattributes(options.Workers,{'numeric'},{'scalar','integer','nonnegative'});
options.Tasks=string(options.Tasks);
assert(all(ismember(options.Tasks,["all","export","classification","rt","unsteady","incremental","identification"])), ...
    'Unknown Figure 5 task.');
paths.root=fullfile(options.OutputRoot,'Figure5');
for part = ["Main","Supplement","checkpoints"]
    folder=fullfile(paths.root,part);
    [ok,msg]=mkdir(folder);
    assert(ok,'Could not create %s: %s',folder,msg);
end
paths.main=fullfile(paths.root,'Main');
paths.supplement=fullfile(paths.root,'Supplement');
paths.checkpoints=fullfile(paths.root,'checkpoints');
% Keep the current GLM features separate from older prediction archives.
paths.main_cache=fullfile(paths.checkpoints,'loso_models.mat');
paths.panel_root=P.results.panels;
if ~isempty(options.PanelRoot), paths.panel_root=options.PanelRoot; end
end
