function [P,C] = figure_setup(gsr)
% Add the manuscript functions and use the PSC dataset by default.
if nargin == 0, gsr = 1; end
P = project_paths('roisignals0322_PSC');
C = params_main();
C.data.GSR = gsr;
P.data.replication_roi_psc = project_location('STEADY_UNSTEADY_REPLICATION_PSC_ROOT', ...
    fullfile(P.results.input_revision,'figure2_raw_and_ple','replication_roi_psc'));
if ~gsr
    P.results.revision = [P.results.revision '_noGSR'];
end
% External tools may also be on the MATLAB path already.
for name = ["SPM","CIFTI","GRAMM"]
    folder = getenv("STEADY_UNSTEADY_" + name + "_ROOT");
    if ~isempty(folder), addpath(folder); end
end
end
