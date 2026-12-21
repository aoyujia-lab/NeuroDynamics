function P = project_paths(roi_version)
%PROJECT_PATHS Centralized path configuration for the steady_unsteady project.
%
%   P = project_paths();
%   P = project_paths('roisignals0322_PSC');

if nargin == 0
    roi_version = 'roisignals0322';
end

config_dir = fileparts(mfilename('fullpath'));
paper_dir = fileparts(config_dir);
P.code.paper = paper_dir;
P.code.analysisfuncs = fullfile(paper_dir, 'funcs');
P.code.config = config_dir;

% ---- External data locations ----
data_root = project_location('STEADY_UNSTEADY_DATA_ROOT',fullfile(paper_dir,'data'));
P.data.root = data_root;
P.data.roisignals = fullfile(data_root, roi_version);
P.data.behav = project_location('STEADY_UNSTEADY_BEHAVIOR_ROOT',fullfile(data_root,'Results','Behavior'));
P.data.events = project_location('STEADY_UNSTEADY_EVENTS_FILE',fullfile(paper_dir,'figure7','network','unsteady_events.csv'));
P.data.confound = project_location('STEADY_UNSTEADY_CONFOUNDS_ROOT',fullfile(data_root,'BIDS_derivative'));
P.data.atlas = project_location('STEADY_UNSTEADY_ATLAS_ROOT',fullfile(data_root,'atlas'));

% ---- Results stay with the data; the repository contains code ----
results_root = project_location('STEADY_UNSTEADY_RESULTS_ROOT',fullfile(data_root,'Results'));
P.results.root = results_root;
P.results.revision = fullfile(results_root, roi_version);
P.results.input_revision = P.results.revision;
setting = getenv('STEADY_UNSTEADY_LINEAR_DETREND');
P.results.linear_detrend = ~strcmp(setting,'0') && strcmp(roi_version,'roisignals0322_PSC');
if P.results.linear_detrend
    P.results.revision = [P.results.revision '_linear_detrend'];
end
P.results.panels = project_location('STEADY_UNSTEADY_PANEL_ROOT',fullfile(data_root,'Figure_Panels'));
P.results.figure_data = project_location('STEADY_UNSTEADY_FIGURE_RESULTS_ROOT', ...
    fullfile(data_root,'Figure_Results'));

if ~isfolder(P.results.revision), mkdir(P.results.revision); end
addpath(P.code.analysisfuncs, P.code.config);
end
