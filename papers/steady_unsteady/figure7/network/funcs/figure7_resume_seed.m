function done = figure7_resume_seed(file, seed, jobs, prior_unsteady, unsteady)
% Invalidate only stale Unsteady jobs. Record the new design before running any.
result = matfile(file, 'Writable', true);
done = result.done;
assert(isequal(result.seed, seed) && isequal(size(done), size(jobs)), ...
    'Seed checkpoint does not match the saved Figure 7 grid: %s.', file);
if ismember('unsteady_design', who(result))
    saved = result.unsteady_design;
else
    saved = prior_unsteady;
end
if isequal(saved, unsteady), return; end

fprintf('Seed %d: refreshing %d Unsteady jobs and reusing %d finished Rest/Steady jobs.\n', ...
    seed, nnz(jobs), nnz(done(~jobs) > 0));
done(jobs) = 0;
result.done = done;
result.unsteady_design = unsteady;
end
