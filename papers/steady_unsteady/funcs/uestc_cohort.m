function [selected,keep] = uestc_cohort(entries,C)
% Recover the archived cohort from either the 50 raw or 49 processed records.
% Match numeric codes rather than positions because preprocessing can change
% the directory listing. Preserve the original order for paired observations.
names = {entries.name};
if isfield(C.data,'excluded_codes')
    token = regexp(names,'^sub-(?:chensteady)?(\d+)','tokens','once');
    assert(~any(cellfun(@isempty,token)),'Unrecognized UESTC participant naming scheme.');
    ids = cellfun(@(x) str2double(x{1}),token);
    assert(numel(unique(ids))==numel(ids),'Duplicate UESTC participant codes.');
    keep = ~ismember(ids,C.data.excluded_codes);
    assert(nnz(keep)==47,'The UESTC analysis requires the 47 archived participants.');
else
    % Support saved configurations with positional exclusions.
    keep = true(size(entries));
    if isfield(C.data,'excludesubjects'), keep(C.data.excludesubjects)=false; end
end
selected = entries(keep);
end
