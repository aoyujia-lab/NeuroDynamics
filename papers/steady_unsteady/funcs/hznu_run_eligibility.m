function eligible = hznu_run_eligibility(config, subjects, sessions)
% Exclude affected subject-session pairs while retaining other runs.
if isstruct(subjects), subjects={subjects.name}; end
eligible = true(numel(subjects), numel(sessions));
if ~isfield(config,'run_qc_exclusions'), return; end
for k = 1:size(config.run_qc_exclusions,1)
    excluded = config.run_qc_exclusions(k,:);
    eligible(strcmp(subjects,excluded{1}),strcmp(sessions,excluded{2})) = false;
end
end
