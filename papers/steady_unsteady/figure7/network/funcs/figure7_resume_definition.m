function [C, F, SC, D, J, plan, prior_unsteady] = figure7_resume_definition(file, C, F, SC, D, J, plan)
% Reuse the exact saved grid and model when resuming an existing archive.
prior_unsteady = {D.width(3), D.onsets{3}};
if ~isfile(file), return; end

old = load(file, 'C', 'F', 'SC', 'D', 'J', 'plan');
assert(strcmp(old.F.run_mode, F.run_mode) && ...
    isfield(old.plan, 'joint') == isfield(plan, 'joint') && ...
    isfield(old.plan, 'default_controls') == isfield(plan, 'default_controls'), ...
    'The archive belongs to a different Figure 7 workflow or run mode.');
if isfield(plan, 'default_controls')
    assert(isequal(old.J, J), 'The saved SC controls use a different configuration table.');
    old.F.seeds = F.seeds;
end
assert(isequal(old.D.width(1:2), D.width(1:2)) && ...
    isequal(old.D.onsets(1:2), D.onsets(1:2)), ...
    'The archive has different Rest or Steady timing. Check the selected output folder.');
events = readmatrix(F.event_file);
elapsed = (events(:,1)-events(1,1))/1000;
streams = {round(elapsed(events(:,2)==6),1)', round(elapsed(events(:,2)==9),1)'};
previous = streams;
previous{2} = round(elapsed(events(:,2)==9) + old.F.right_unsteady_shift,1)';
previous = cellfun(@(t) t(t>=0 & t<=old.D.duration-old.D.width(3)), ...
    previous, 'UniformOutput', false);
assert(isequal(previous, old.D.onsets{3}), ...
    'The event file does not reproduce the archive''s original Unsteady onsets.');
prior_unsteady = {old.D.width(3), old.D.onsets{3}};

old.F.n_workers = F.n_workers;
old.F.output_root = F.output_root;
old.F.event_file = F.event_file;
old.F.unsteady_pulse_width = F.unsteady_pulse_width;
old.F.right_unsteady_shift = 0;
old.D.event_file = F.event_file;
old.D.right_unsteady_shift = 0;
old.D.width(3) = F.unsteady_pulse_width;
old.D.onsets{3} = cellfun(@(t) t(t>=0 & t<=old.D.duration-old.D.width(3)), ...
    streams, 'UniformOutput', false);
[C, F, SC, D, J, plan] = deal(old.C, old.F, old.SC, old.D, old.J, old.plan);
end
