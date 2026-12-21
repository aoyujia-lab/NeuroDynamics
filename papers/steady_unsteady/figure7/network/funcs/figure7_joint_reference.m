function reference = figure7_joint_reference(folder, source, C, F, SC, D, J)
% Identify empirical-SC configurations that match a saved joint-intensity run.
reference = [];
archive = 'simulation_results_joint_intensity_0to0p5_step0p05';
if isempty(source)
    candidates = {fullfile(folder, 'results', archive, 'full')};
else
    candidates = {source};
end
settings = {'balloon', 'nfft', 'frequency_limits', 'drop_TR', 'balloon_trim_sec', ...
    'target_frequencies', 'welch_window', 'welch_overlap', 'networks'};
empirical = find(J.SC == 1);
for k = 1:numel(candidates)
    definition = fullfile(candidates{k}, 'analysis_definition.mat');
    if ~isfile(definition), continue; end
    old = load(definition, 'C', 'F', 'SC', 'D', 'J', 'plan');
    same_settings = all(cellfun(@(name) isfield(old.F, name) && ...
        isequal(old.F.(name), F.(name)), settings));
    if ~isfield(old.plan, 'joint') || ~strcmp(old.F.run_mode, 'full') || ...
            ~isequal(old.C, C) || ~same_settings || ...
            ~isequal(old.SC.weights, SC.weights) || ~isequal(old.SC.group, SC.group) || ...
            ~isequal(old.SC.atlas.ParcelID, SC.atlas.ParcelID) || ...
            ~isequal(old.SC.input_mask{1}, SC.input_mask{1}) || ...
            ~isequal(old.D.onsets(1:2), D.onsets(1:2)) || ...
            old.D.width(2) ~= D.width(2)
        continue
    end
    [found, jobs] = ismember(J{empirical, :}, old.J{:, J.Properties.VariableNames}, 'rows');
    if ~all(found), continue; end
    reference = struct('folder', candidates{k}, 'jobs', jobs, 'destination', empirical, ...
        'nJob', height(old.J), 'unsteady', {{old.D.width(3), old.D.onsets{3}}});
    fprintf('Checking empirical SC checkpoints in %s.\n', reference.folder);
    return
end
fprintf('No matching joint-intensity archive definition. Empirical SC will run in this archive.\n');
end
