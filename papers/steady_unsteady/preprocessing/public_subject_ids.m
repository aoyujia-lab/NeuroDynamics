function [ids, numbers] = public_subject_ids(values)
% Normalize cohort-local input labels before writing any derived artifact.
values = string(values);
tokens = regexp(cellstr(values), '^sub-[A-Za-z]*([0-9]+)[A-Za-z]*$', 'tokens', 'once');
assert(all(~cellfun(@isempty,tokens),'all'), ...
    'A subject label cannot be normalized. Use a private crosswalk to assign numeric IDs first.');
numbers = cellfun(@(part) str2double(part{1}),tokens);
assert(all(isfinite(numbers) & numbers > 0 & numbers <= flintmax,'all'), ...
    'Subject numbers must be positive integers.');
ids = compose("sub-%02d",numbers);
assert(numel(unique(values)) == numel(unique(ids)), ...
    'Multiple input labels resolve to the same subject identifier.');
end
